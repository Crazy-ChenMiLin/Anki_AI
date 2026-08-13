"""
Main hands-free reviewer that orchestrates the review process.
"""

import threading
from typing import Optional

from aqt import mw
from aqt.reviewer import Reviewer
from aqt.utils import showWarning
from anki.cards import Card
from anki.hooks import wrap

from .config import Config
from .services import TTSService, STTService, OCRService, ScoringService


def _js_escape(text: str) -> str:
    """Escape a string so it can be embedded safely inside a JS string literal.

    Handles backslashes, quotes, and newlines. User-supplied text (recognized
    speech, AI results) is always passed through this before being injected
    into ``mw.web.eval`` templates via the ``textContent`` API.
    """
    if text is None:
        text = ""
    text = str(text)
    return (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("'", "\\'")
        .replace("\n", "\\n")
        .replace("\r", "")
    )


def _safe_console_text(text: str) -> str:
    """Make text safe for the current stdout encoder (Windows GBK console)."""
    import sys
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        return text.encode(encoding, errors="backslashreplace").decode(
            encoding, errors="replace")
    except Exception:
        return text.encode("ascii", errors="backslashreplace").decode("ascii")


# Status-lamp metadata for the runtime status panel.
# Maps (group, state) -> (css_color, chinese_label).
# Color rule: green=working/active, gray=idle/disabled, yellow=processing,
# red=error.
_STATUS_META = {
    "auto": {
        "active": ("#22c55e", "开启"),
        "off":    ("#6b7280", "已关闭"),
        "error":  ("#ef4444", "错误"),
    },
    "input": {
        "idle":        ("#6b7280", "空闲"),
        "listening":   ("#22c55e", "正在听"),
        "recognizing": ("#f59e0b", "识别中"),
        "error":       ("#ef4444", "错误"),
    },
    "output": {
        "idle":    ("#6b7280", "空闲"),
        "speaking": ("#22c55e", "正在朗读"),
        "stopped": ("#6b7280", "已停止"),
        "error":   ("#ef4444", "错误"),
    },
    "ai": {
        "idle":     ("#6b7280", "空闲"),
        "ready":    ("#22c55e", "可用"),
        "thinking": ("#f59e0b", "判断中"),
        "ignored":  ("#f59e0b", "已忽略"),
        "error":    ("#ef4444", "错误"),
    },
}


def _panel_status_lamp(group: str, state: str):
    """Return (css_color, label) for a status lamp, defaulting to grey 'unknown'."""
    meta = _STATUS_META.get(group, {})
    if state in meta:
        return meta[state]
    return ("#6b7280", "—")


class HandsFreeReviewer:
    """
    Orchestrates the hands-free review process.

    Flow:
    1. When a card is shown, extract text (including OCR)
    2. Read the front of the card via TTS
    3. Wait for user's verbal answer via STT
    4. Compare answer to back of card
    5. Score and apply rating
    6. Move to next card
    """

    def __init__(self, config: Config):
        self.config = config
        self.is_active = False

        # Debug panel state
        # (timestamp, level, message)
        self._debug_logs: list[tuple[str, str, str]] = []
        self._debug_panel_visible = False

        # User-facing guidance/status panel state
        self._user_panel_visible = False
        self._user_panel_collapsed = getattr(
            config.display, "user_panel_collapsed", False)
        self._nl_panel_updated = False

        # Live state of the runtime status panel. Merged incrementally by
        # ``_update_user_panel`` and rendered by ``_panel_status_js``.
        self._panel_state = {
            "auto": "active",
            "input": "idle",
            "output": "idle",
            "ai": "ready",
            "status": "启动中…",
            "heard": "—",
            "ai_text": "—",
            "action": "—",
        }

        # Initialize services
        self.tts = TTSService(config.tts)
        self.stt = STTService(config.stt, config.llm)
        self.ocr = OCRService(config.ocr, config.llm.openai_api_key)
        self.scoring = ScoringService(config)

        # Connect debug loggers to services
        self.tts.set_debug_logger(self.debug_log)
        self.stt.set_debug_logger(self.debug_log)
        self.scoring.set_debug_logger(self.debug_log)

        # State
        self._current_card: Optional[Card] = None
        self._front_text: str = ""
        self._back_text: str = ""
        self._processing = False
        self._review_thread: Optional[threading.Thread] = None

        # --- P0 run-safety shell state ---------------------------------
        # Session token (single-flight): a counter that only ever increases.
        # Each spawned review thread captures it; if it ever differs from the
        # live token the thread is stale and must abort. Rotated on every new
        # card and on stop(). See _next_token / _is_valid / _card_bound.
        self._token = 0
        self._token_lock = threading.Lock()   # guards self._token
        self._audio_lock = threading.Lock()   # serializes TTS / STT
        self._active_card_id = None           # card id the live token is bound to

        # Original reviewer methods (for restoration)
        self._original_show_question = None
        self._original_show_answer = None

    def debug_log(self, message: str, level: str = "info"):
        """
        Log a message to the debug panel and file.

        Args:
            message: The message to log
            level: One of 'info', 'success', 'warning', 'error', 'ai', 'tts', 'stt'
        """
        from datetime import datetime
        from .utils.logger import log_debug, log_info, log_warning, log_error

        timestamp = datetime.now().strftime("%H:%M:%S")

        # Log to file based on level
        log_msg = f"[{level.upper()}] {message}"
        if level in ("error",):
            log_error(message)
        elif level in ("warning",):
            log_warning(message)
        else:
            log_debug(message)

        # Also print to console
        print(_safe_console_text(f"[HF {level.upper()}] {message}"))

        # Store in memory (keep last 100 logs)
        self._debug_logs.append((timestamp, level, message))
        if len(self._debug_logs) > 100:
            self._debug_logs.pop(0)

        # Update panel if visible
        if self._debug_panel_visible:
            self._append_debug_log(timestamp, level, message)

    def start(self):
        """Start hands-free review mode."""
        if self.is_active:
            return

        self.is_active = True
        # Fresh session for the safety shell: clear any stale token/binding.
        self._token = 0
        self._active_card_id = None
        self._debug_logs.clear()
        self._nl_panel_updated = False

        # Show debug panel if enabled
        if self.config.display.show_debug_console:
            self._show_debug_panel()

        # Show the user-facing guidance/status panel
        if self.config.display.show_user_panel:
            self._show_user_panel()
            # Honest status: if the automatic review loop is disabled (the
            # default / safety mode), say so instead of "等待卡片" which would
            # look like it is stuck.
            auto_on = getattr(
                self.config.display, "auto_review_enabled", False)
            self._update_user_panel(
                status=("已启动（自动复习已禁用·安全模式）"
                        if not auto_on else "已启动，等待卡片"),
                auto_state="active", input_state="idle",
                output_state="idle", ai_state="ready")

        self.debug_log("Hands-free mode started", "success")

        # Hook into the reviewer
        self._hook_reviewer()

        # Auto-calibrate microphone
        self._auto_calibrate_mic()

        # Show OCR-unavailable indicator only when OCR is off AND the current
        # card actually has images (pure-text cards should not show it).
        if not self.ocr.is_available():
            has_images = False
            try:
                card = mw.reviewer.card if mw and mw.reviewer else None
                if card is not None:
                    q = getattr(card, "question", "") or ""
                    a = getattr(card, "answer", "") or ""
                    has_images = ("<img" in q) or ("<img" in a)
            except Exception:
                has_images = False
            self._show_ocr_disabled_indicator(has_images)

        # If we're already in review, process current card
        if mw.state == "review" and mw.reviewer.card:
            self._on_question_shown()

    def _auto_calibrate_mic(self):
        """Automatically calibrate microphone threshold."""
        self.debug_log("Starting microphone auto-calibration...", "stt")
        try:
            # Show calibration message
            def show_calibrating():
                if mw and mw.web:
                    mw.web.eval('''
                        (function() {
                            // Remove any existing indicator first
                            let old = document.getElementById("hf-calibration-indicator");
                            if (old) old.remove();
                            
                            let ind = document.createElement("div");
                            ind.id = "hf-calibration-indicator";
                            ind.style.cssText = "position:fixed;top:50%;left:50%;transform:translate(-50%,-50%);background:rgba(0,0,0,0.9);color:white;padding:30px 50px;border-radius:15px;font-weight:bold;z-index:9999;text-align:center;";
                            ind.innerHTML = "<div style='font-size:24px;margin-bottom:10px;'>🎤 Calibrating...</div><div style='font-size:14px;'>Stay quiet for a moment</div>";
                            document.body.appendChild(ind);
                        })();
                    ''')
            mw.taskman.run_on_main(show_calibrating)

            # Wait for UI to update
            import time
            time.sleep(0.8)

            self.debug_log("Measuring ambient noise...", "stt")
            ambient, speech = self.stt.calibrate(duration=1.5)

            # Set threshold slightly above ambient
            new_threshold = max(300, int(ambient * 1.5))
            self.config.stt.energy_threshold = new_threshold
            self.stt.update_threshold(
                new_threshold, self.config.stt.dynamic_threshold)

            self.debug_log(
                f"Calibration complete: ambient={ambient}, threshold={new_threshold}", "success")

            # Show result
            def show_result():
                if mw and mw.web:
                    mw.web.eval(f'''
                        (function() {{
                            let ind = document.getElementById("hf-calibration-indicator");
                            if (ind) {{
                                ind.innerHTML = "<div style='font-size:24px;margin-bottom:10px;'>✅ Calibrated</div><div style='font-size:14px;'>Threshold: {new_threshold}</div>";
                                setTimeout(() => ind.remove(), 1500);
                            }}
                        }})();
                    ''')
            mw.taskman.run_on_main(show_result)
            time.sleep(1.5)

        except Exception as e:
            self.debug_log(f"Calibration FAILED: {e}", "error")
            print(f"[Hands-Free] Auto-calibration failed: {e}")
            # Hide indicator on error

            def hide_indicator():
                if mw and mw.web:
                    mw.web.eval(
                        'document.getElementById("hf-calibration-indicator")?.remove();')
            mw.taskman.run_on_main(hide_indicator)

    def stop(self):
        """Stop hands-free review mode."""
        self.is_active = False
        self._processing = False
        # P0: invalidate the session token so any in-flight background review
        # thread aborts at its next checkpoint instead of racing on a dead
        # reviewer / TTS / STT.
        self._invalidate_token()
        self.debug_log("Hands-free mode stopped", "info")

        # Update + hide the user-facing panel.
        # "关闭" is an intentional exit of Hands-Free (not a pause), so make the
        # feedback explicit before the panel disappears — otherwise the user
        # experiences it as a crash.
        if self._user_panel_visible:
            self._update_user_panel(
                status="已关闭 Hands-Free",
                action="已关闭自动复习，可继续手动使用 Anki",
                auto_state="off", input_state="idle",
                output_state="idle", ai_state="idle")
            # Keep the closing message visible briefly, then remove.
            def delayed_hide():
                if mw and mw.web:
                    mw.web.eval(
                        'setTimeout(function(){'
                        'document.getElementById("hf-user-panel")?.remove();'
                        '}, 2000);')
            mw.taskman.run_on_main(delayed_hide)
            self._user_panel_visible = False

        # Hide debug panel
        self._hide_debug_panel()

        # Hide OCR disabled indicator
        self._hide_ocr_disabled_indicator()

        # Stop any ongoing TTS/STT
        self.tts.stop()
        self.stt.stop_recording()

        # Unhook reviewer
        self._unhook_reviewer()

    def _hook_reviewer(self):
        """Hook into Anki's reviewer to intercept card display."""
        from aqt.gui_hooks import reviewer_did_show_question, reviewer_did_show_answer

        reviewer_did_show_question.append(self._on_question_shown)
        reviewer_did_show_answer.append(self._on_answer_shown)

    def _unhook_reviewer(self):
        """Remove hooks from reviewer."""
        from aqt.gui_hooks import reviewer_did_show_question, reviewer_did_show_answer

        try:
            reviewer_did_show_question.remove(self._on_question_shown)
        except ValueError:
            pass

        try:
            reviewer_did_show_answer.remove(self._on_answer_shown)
        except ValueError:
            pass

    # ------------------------------------------------------------------
    # P0 run-safety shell
    #
    # The automatic review loop spawns one background thread per shown card.
    # Without guards, a fast card change (or a still-running previous thread)
    # races on Anki's reviewer / TTS / STT and can crash the process. Four
    # mechanisms make it safe:
    #
    #   1. session token   — a counter that only ever increases. Each spawned
    #      thread captures it; if it ever differs from the live token the
    #      thread is stale and must abort. Rotating it on every new card
    #      (single-flight) and on stop() kills any in-flight thread cleanly.
    #   2. single-flight   — _on_question_shown rotates the token before
    #      spawning exactly one new thread, so at most one valid thread runs.
    #   3. card binding    — destructive actions (rating / bury) only run when
    #      the reviewer is still showing the EXACT card the thread was spawned
    #      for (re-checked inside the main-thread closure too).
    #   4. serialized audio — _safe_speak / _safe_listen wrap every TTS/STT
    #      call in a lock so two threads can never interleave audio, and they
    #      re-check the token after acquiring the lock (so a just-invalidated
    #      thread won't start a new audio op).
    # ------------------------------------------------------------------
    def _next_token(self, card_id) -> int:
        """Rotate the session token, bind it to ``card_id``, and return it.

        Call exactly once per spawn. Invalidates any previously spawned
        review thread (its captured token no longer matches), enforcing
        single-flight.
        """
        with self._token_lock:
            self._token += 1
            self._active_card_id = card_id
            return self._token

    def _invalidate_token(self):
        """Force any in-flight review thread to abort at its next checkpoint."""
        with self._token_lock:
            self._token += 1
            self._active_card_id = None

    def _is_valid(self, token: int) -> bool:
        """True iff ``token`` is still the live session token AND we're active."""
        return self.is_active and self._token == token

    def _card_bound(self, token, card_id) -> bool:
        """True iff the session is valid AND the reviewer is still showing the
        exact card ``card_id``. Guards destructive actions."""
        if not self._is_valid(token):
            return False
        try:
            return (mw.state == "review"
                    and mw.reviewer is not None
                    and mw.reviewer.card is not None
                    and mw.reviewer.card.id == card_id)
        except Exception:
            return False

    def _safe_speak(self, text, token, rate=None, blocking=True) -> bool:
        """Speak ``text`` only if the session is still valid, serialized so
        audio never interleaves with another thread. Returns True if it
        actually spoke. Aborts (returns False) if invalidated while waiting
        for the audio lock."""
        if not text:
            return False
        if not self._is_valid(token):
            return False
        with self._audio_lock:
            if not self._is_valid(token):
                return False
            try:
                if rate is not None:
                    self.tts.set_rate(rate)
                self.tts.speak(text, blocking=blocking)
                return True
            except Exception as e:
                self.debug_log(f"TTS speak failed: {e}", "error")
                return False

    def _safe_listen(self, token, **kwargs):
        """Listen for speech only if the session is valid, serialized with
        TTS. Returns recognized text (or None). Aborts if invalidated."""
        if not self._is_valid(token):
            return None
        with self._audio_lock:
            if not self._is_valid(token):
                return None
            try:
                return self.stt.listen_and_recognize(**kwargs)
            except Exception as e:
                self.debug_log(f"STT listen failed: {e}", "error")
                return None

    def _on_question_shown(self, card: Optional[Card] = None):
        """Called when a question is shown."""
        if not self.is_active:
            return

        # SAFETY kill-switch: the automatic review loop is opt-in. When
        # disabled we never spawn a background review thread. The plugin still
        # loads and the panel renders safely for inspection.
        if not getattr(self.config.display, "auto_review_enabled", False):
            self.debug_log(
                "Auto review flow is DISABLED (auto_review_enabled=False); "
                "skipping automatic thread spawn.", "info")
            return

        if card is None:
            card = mw.reviewer.card

        if card is None:
            return

        # --- P0 single-flight -------------------------------------------
        # Rotate the session token (invalidating any in-flight thread from a
        # previous card) and spawn exactly one new review thread bound to this
        # card. The previous thread aborts at its next checkpoint instead of
        # racing with the new one. Interrupt any in-flight audio so the old
        # thread releases the audio lock promptly (otherwise the new thread
        # could block for up to max_recording_time).
        self._current_card = card
        token = self._next_token(card.id)
        self._processing = True
        try:
            self.stt.stop_recording()
        except Exception:
            pass
        try:
            self.tts.stop()
        except Exception:
            pass
        self.debug_log(
            f"Spawning review thread for card #{card.id} (token={token})",
            "info")

        self._review_thread = threading.Thread(
            target=self._process_question,
            args=(card, token),
            daemon=True
        )
        self._review_thread.start()

    def _on_answer_shown(self, card: Optional[Card] = None):
        """Called when an answer is shown (shouldn't happen in hands-free mode)."""
        # In hands-free mode, we handle everything ourselves
        pass

    def _process_question(self, card: Card, token: int):
        """Process a question card - read it and get user's answer.

        ``token`` is the session token captured at spawn. The P0 run-safety
        shell invalidates it whenever a newer card is shown or the plugin
        stops, so this thread must abort at its next checkpoint if the token
        no longer matches. All TTS/STT goes through ``_safe_speak`` /
        ``_safe_listen`` (serialized + token-checked) and all destructive
        actions (rating / bury) go through ``_card_bound``-guarded helpers, so
        a stale thread can never race another or grade the wrong card.
        """
        # Stale-thread guard: if our token was already rotated/invalidated
        # before we even started, do nothing.
        if not self._is_valid(token):
            self.debug_log(
                f"Aborting review for card #{card.id}: session token invalid "
                f"(token={token}, live={self._token}).", "warning")
            return

        try:
            self.debug_log(f"Processing card #{card.id}", "info")

            # Get card content
            note = card.note()

            # Get front template
            template = card.template()

            # Check for deck-specific settings
            deck_id = card.did
            deck = mw.col.decks.get(deck_id)
            deck_name = deck.get("name", "") if deck else ""

            # Get deck-specific language
            deck_language = self.config.deck_settings.get_language_for_deck(
                deck_name)
            if deck_language:
                self.debug_log(
                    f"Using deck language: {deck_language} (deck: {deck_name})", "info")
                self._current_language = deck_language
            else:
                self._current_language = self.config.tts.language

            # Get deck-specific field settings
            deck_fields = self.config.deck_settings.get_fields_for_deck(
                deck_name)
            self._current_deck_fields = deck_fields  # Store for extraction

            # Get card content from note fields (cleaner than HTML)
            self._front_text, self._back_text = self._extract_card_text(
                card, note, deck_fields)

            self.debug_log(
                f"Front: {self._front_text[:50]}...", "info") if self._front_text else None
            self.debug_log(
                f"Back: {self._back_text[:50]}...", "info") if self._back_text else None

            # Remove front text from back (Anki includes front in answer)
            if self._front_text and self._back_text.startswith(self._front_text):
                self._back_text = self._back_text[len(
                    self._front_text):].strip()

            # Set TTS language (deck-specific or default)
            self.tts.set_language(self._current_language)

            # Read card ease if configured
            if self.config.tts.read_card_ease:
                ease_text = self._get_ease_description(card)
                if ease_text:
                    self.debug_log(f"TTS: Speaking ease '{ease_text}'", "tts")
                    # Default rate for ease
                    if not self._safe_speak(ease_text, token,
                                            rate=self.config.tts.rate):
                        return

            # Read the question (front rate)
            if self._front_text:
                self.debug_log(f"TTS: Speaking question", "tts")
                self._update_user_panel(
                    status="正在朗读题目",
                    output_state="speaking", input_state="idle")
                if not self._safe_speak(self._front_text, token,
                                        rate=self.config.tts.front_rate):
                    return

            if not self._is_valid(token):
                return

            self._update_user_panel(
                status="请开始回答", output_state="idle")
            self._nl_panel_updated = False

            # Start listening for user's answer (no prompt - just listen)
            self.debug_log(f"STT: Listening for answer...", "stt")
            user_answer = self._safe_listen(
                token,
                on_recording_start=self._on_recording_start,
                on_recording_end=self._on_recording_end,
            )
            if not self._is_valid(token):
                return

            # Show what was recognized on screen (debug)
            self._show_recognized_text(user_answer)
            self.debug_log(
                f"STT: Recognized: '{user_answer or '(nothing)'}'", "stt")

            if not self._is_valid(token):
                return

            # Check for voice commands (STOP, SKIP, NEXT, DISABLE)
            voice_command = self._parse_voice_command(
                user_answer) if user_answer else None
            if voice_command:
                self.debug_log(f"Voice command: {voice_command}", "info")
                if voice_command == "disable":
                    # Fully disable the plugin
                    self.config.enabled = False
                    self.config.save()
                    self.stop()
                    self.debug_log(
                        "Plugin disabled by voice command", "warning")
                    return
                elif voice_command == "stop":
                    self.stop()
                    return
                elif voice_command in ("skip", "next"):
                    # Bury the current card (明天再来). Guarded so a stale
                    # thread can't bury a card the user has since navigated to.
                    self._bury_card(token, card.id)
                    return

            # Check if user said a rating number instead of an answer
            voice_rating = self._parse_voice_rating(
                user_answer) if user_answer else None
            if voice_rating is None and user_answer:
                # Fallback: let the LLM interpret free-form self-assessment
                voice_rating = self._parse_natural_language_rating(
                    user_answer, answer_is_shown=False)

            if voice_rating:
                # User said "1", "2", "3", or "4" - use as manual rating
                self.debug_log(
                    f"Manual rating detected: {voice_rating}", "info")
                if not self._nl_panel_updated:
                    self._update_user_panel(
                        ai=f"手动评分：{self._rating_label(voice_rating)}",
                        ai_state="ready")
                self._show_rating_indicator(voice_rating)

                # Read the correct answer so they can learn
                if voice_rating < 3 and self._back_text:
                    answer_prefix = self._get_localized_prompt("answer_was")
                    if not self._safe_speak(
                            f"{answer_prefix} {self._back_text}", token,
                            rate=self.config.tts.back_rate):
                        return

                self._apply_rating(voice_rating, token, card.id)

            elif user_answer:
                # Score the answer
                self.debug_log(
                    f"Scoring answer with method: {self.config.scoring.method}", "scoring")
                try:
                    score, rating = self.scoring.score_answer(
                        user_answer,
                        self._back_text,
                        self._front_text
                    )
                    self.debug_log(
                        f"Score: {score:.2f} → Rating: {rating}", "scoring")
                    self._update_user_panel(
                        ai=f"语义评分 score={score:.2f} → {self._rating_label(rating)}",
                        ai_state="ready")
                except Exception as e:
                    self.debug_log(f"Grading ERROR: {e}", "error")
                    if not self._safe_speak(
                            self._get_localized_prompt("grading_error"), token):
                        return
                    self._bury_card(token, card.id)
                    return

                # Announce result (if enabled)
                if self.config.announcement.enabled:
                    result_text = self._get_rating_announcement(rating)
                    if result_text:  # Only speak if there's something to say
                        if not self._safe_speak(result_text, token):
                            return

                # Show visual indicator
                self._show_rating_indicator(rating)

                # Also read the correct answer if wrong
                if rating < 3 and self._back_text:
                    answer_prefix = self._get_localized_prompt("answer_was")
                    if not self._safe_speak(
                            f"{answer_prefix} {self._back_text}", token,
                            rate=self.config.tts.back_rate):
                        return

                # Apply rating
                self._apply_rating(rating, token, card.id)
            else:
                # No answer detected - show answer first, then prompt for rating
                if not self._card_bound(token, card.id):
                    return
                mw.taskman.run_on_main(self._show_answer)

                # Brief pause to let user see the answer
                import time
                time.sleep(0.5)

                # Re-check: the user may have navigated away during the pause.
                if not self._card_bound(token, card.id):
                    return

                # Read the correct answer
                if self._back_text:
                    answer_prefix = self._get_localized_prompt("answer_was")
                    if not self._safe_speak(
                            f"{answer_prefix} {self._back_text}", token,
                            rate=self.config.tts.back_rate):
                        return

                # Now prompt for rating
                if not self._safe_speak(
                        self._get_localized_prompt("say_rating_or_skip"), token):
                    return
                self._update_user_panel(status="请说出评分（1-4）")
                self._nl_panel_updated = False

                # Listen for rating
                rating_response = self._safe_listen(
                    token,
                    on_recording_start=self._on_recording_start,
                    on_recording_end=self._on_recording_end,
                )
                if not self._is_valid(token):
                    return

                # Show what was recognized (debug)
                self._show_recognized_text(rating_response)

                if not self._is_valid(token):
                    return

                voice_rating = self._parse_voice_rating(
                    rating_response) if rating_response else None
                if voice_rating is None and rating_response:
                    # Fallback: user is choosing a rating, be more aggressive
                    voice_rating = self._parse_natural_language_rating(
                        rating_response, answer_is_shown=True)

                if voice_rating:
                    self._show_rating_indicator(voice_rating)
                    self._apply_rating_after_answer(voice_rating, token, card.id)
                else:
                    # Still no rating - skip this card (bury = 明天再来)
                    if not self._safe_speak(
                            self._get_localized_prompt("skipping"), token):
                        return
                    self._bury_card(token, card.id)

        except Exception as e:
            from .utils.logger import log_exception
            log_exception(e, f"_process_question card={card.id}")
            self.debug_log(f"Error processing question: {e}", "error")
            try:
                if not self._safe_speak(
                        self._get_localized_prompt("error_skip"), token):
                    return
                self._bury_card(token, card.id)
            except Exception as e2:
                log_exception(e2, "_process_question - error recovery")

    def _extract_card_text(self, card: Card, note, include_fields: list[str] | None = None) -> tuple[str, str]:
        """
        Extract front and back text from card using note fields.
        Filters fields based on include_fields (per-deck) or default skip list.

        Args:
            card: The Anki card
            note: The note associated with the card
            include_fields: Optional list of field names to include (from deck settings).
                           If set, only these fields are read.
                           If None/empty, uses default skip list.
        """
        import re

        field_names = list(note.keys())
        field_values = list(note.fields)

        # Get default skip fields
        default_skip = [f.lower()
                        for f in self.config.deck_settings.get_default_skip_fields()]

        # Normalize include_fields
        include_set = [f.lower()
                       for f in include_fields] if include_fields else []

        def should_include_field(name: str) -> bool:
            name_lower = name.lower()
            # If include_fields is set for this deck, only include those
            if include_set:
                return name_lower in include_set
            # Otherwise, include unless in default skip list
            return name_lower not in default_skip

        def clean_field_value(value: str) -> str:
            """Clean field value - remove sound tags, HTML, etc."""
            if not value:
                return ""
            # Remove [sound:...] tags
            value = re.sub(r'\[sound:[^\]]+\]', '', value)
            # Remove HTML tags
            value = re.sub(r'<[^>]+>', ' ', value)
            # Clean up whitespace
            value = re.sub(r'\s+', ' ', value).strip()
            return value

        # Build text from filtered fields
        filtered_texts = []
        for name, value in zip(field_names, field_values):
            if should_include_field(name):
                cleaned = clean_field_value(value)
                if cleaned:
                    filtered_texts.append(cleaned)

        combined_text = " ".join(filtered_texts)

        # Get the card template to determine front/back split
        template = card.template()
        front_template = template.get("qfmt", "")
        back_template = template.get("afmt", "")

        # Find which fields are on front vs back by checking template references
        front_fields = []
        back_fields = []

        for name, value in zip(field_names, field_values):
            if not should_include_field(name):
                continue
            cleaned = clean_field_value(value)
            if not cleaned:
                continue
            # Check if field is referenced in templates
            field_ref = f"{{{{{name}}}}}"
            if field_ref in front_template:
                front_fields.append(cleaned)
            if field_ref in back_template and field_ref not in front_template:
                back_fields.append(cleaned)

        # Fallback: if no template parsing worked, use first field as front, rest as back
        if not front_fields and not back_fields and filtered_texts:
            front_fields = [filtered_texts[0]]
            back_fields = filtered_texts[1:] if len(filtered_texts) > 1 else []

        front_text = " ".join(front_fields)
        back_text = " ".join(back_fields)

        return front_text, back_text

    def _get_ease_description(self, card: Card) -> str:
        """Get description of card ease/status."""
        is_german = self.config.tts.language == "de"

        if card.type == 0:  # New card
            return "Neue Karte." if is_german else "New card."
        elif card.type == 1:  # Learning
            return "Lernkarte." if is_german else "Learning card."
        elif card.type == 2:  # Review
            if card.factor:
                ease_percent = card.factor / 10
                if ease_percent >= 250:
                    return "Gut bekannte Karte." if is_german else "Well known card."
                elif ease_percent >= 200:
                    return "Bekannte Karte." if is_german else "Familiar card."
                else:
                    return "Schwierige Karte." if is_german else "Difficult card."
        elif card.type == 3:  # Relearning
            return "Wiederholungskarte." if is_german else "Relearning card."
        return ""

    def _on_recording_start(self):
        """Called when recording starts."""
        # Update the user-facing status panel
        self._update_user_panel(status="正在听你说", input_state="listening")
        # Show recording indicator (with debug level display if enabled)
        show_recording = self.config.display.show_recording_indicator
        show_audio_monitor = self.config.display.show_audio_level_monitor
        threshold = self.config.stt.energy_threshold

        def show_indicator():
            if mw and mw.web:
                debug_html = ""
                if show_audio_monitor:
                    debug_html = f'''
                        <div id="hf-debug-panel" style="position:fixed;top:50px;right:10px;background:rgba(0,0,0,0.85);color:white;padding:15px;border-radius:10px;font-family:monospace;font-size:12px;z-index:9999;min-width:200px;">
                            <div style="margin-bottom:8px;font-weight:bold;">🔊 Audio Debug</div>
                            <div>Threshold: <span style="color:#e74c3c;">{threshold}</span></div>
                            <div>Level: <span id="hf-audio-level">0</span></div>
                            <div style="margin-top:8px;background:#333;border-radius:5px;height:20px;overflow:hidden;">
                                <div id="hf-level-bar" style="height:100%;width:0%;background:#27ae60;transition:width 0.1s;"></div>
                            </div>
                            <div id="hf-level-history" style="margin-top:8px;height:60px;background:#222;border-radius:5px;display:flex;align-items:flex-end;padding:2px;gap:1px;"></div>
                        </div>
                    '''

                if not show_recording:
                    return

                mw.web.eval(f'''
                    (function() {{
                        let ind = document.getElementById("hf-recording-indicator");
                        if (!ind) {{
                            ind = document.createElement("div");
                            ind.id = "hf-recording-indicator";
                            ind.style.cssText = "position:fixed;top:10px;right:10px;background:#e74c3c;color:white;padding:10px 20px;border-radius:20px;font-weight:bold;z-index:9999;animation:pulse 1s infinite;";
                            ind.innerHTML = "🎤 Recording...";
                            document.body.appendChild(ind);
                            
                            if (!document.getElementById("hf-pulse-style")) {{
                                let style = document.createElement("style");
                                style.id = "hf-pulse-style";
                                style.textContent = "@keyframes pulse {{ 0%,100% {{ opacity: 1; }} 50% {{ opacity: 0.5; }} }}";
                                document.head.appendChild(style);
                            }}
                        }}
                        ind.style.display = "block";
                        
                        // Add debug panel if enabled
                        let debugPanel = document.getElementById("hf-debug-panel");
                        if (debugPanel) debugPanel.remove();
                        
                        if ({str(show_audio_monitor).lower()}) {{
                            document.body.insertAdjacentHTML("beforeend", `{debug_html}`);
                        }}
                    }})();
                ''')
        mw.taskman.run_on_main(show_indicator)

        # Start audio level monitoring if enabled
        if show_audio_monitor:
            self._start_debug_audio_monitor()

    def _on_recording_end(self):
        """Called when recording ends."""
        # Update the user-facing status panel
        self._update_user_panel(
            status="正在识别语音", input_state="recognizing")
        # Stop debug monitor
        self._stop_debug_audio_monitor()

        # Hide recording indicator and debug panel
        def hide_indicator():
            if mw and mw.web:
                mw.web.eval('''
                    (function() {
                        let ind = document.getElementById("hf-recording-indicator");
                        if (ind) ind.style.display = "none";
                        let debug = document.getElementById("hf-debug-panel");
                        if (debug) debug.remove();
                    })();
                ''')
        mw.taskman.run_on_main(hide_indicator)

    def _show_recognized_text(self, text: Optional[str]):
        """Show the recognized text on screen for debugging."""
        # The right-side panel's "最近识别" must ALWAYS reflect the latest
        # utterance — it is independent of the (legacy) centered overlay
        # toggle below. Updating it first guarantees the panel never lags
        # behind just because the old overlay is turned off.
        self._update_user_panel(
            heard=text if text else "(没听清)", input_state="idle")

        # The centered on-screen overlay is an optional, separate display.
        if not self.config.display.show_user_answer:
            # Route through debug_log so user speech is never printed raw to
            # the Windows console (avoids UnicodeEncodeError) and still lands
            # in the file log / debug terminal.
            self.debug_log(
                f"STT: Recognized: {text if text else '(nothing)'}", "stt")
            return

        recognized = text if text else "(nothing recognized)"
        self.debug_log(f"STT: Recognized: {recognized}", "stt")

        def show_text():
            if mw and mw.web:
                # Escape text for JS
                escaped = recognized.replace("\\", "\\\\").replace(
                    '"', '\\"').replace("'", "\\'")
                escaped = escaped.replace("\n", " ").replace("\r", "")

                color = "#27ae60" if text else "#e74c3c"

                mw.web.eval(f'''
                    (function() {{
                        // Remove old indicator
                        let old = document.getElementById("hf-recognized-text");
                        if (old) old.remove();
                        
                        let ind = document.createElement("div");
                        ind.id = "hf-recognized-text";
                        ind.style.cssText = "position:fixed;bottom:20px;left:50%;transform:translateX(-50%);background:rgba(0,0,0,0.9);color:white;padding:15px 30px;border-radius:10px;font-size:16px;z-index:9999;max-width:80%;text-align:center;border-left:4px solid {color};";
                        ind.innerHTML = '<div style="font-size:12px;color:#888;margin-bottom:5px;">🎤 You said:</div><div style="color:{color};font-weight:bold;">{escaped}</div>';
                        document.body.appendChild(ind);
                        
                        // Auto-hide after 3 seconds
                        setTimeout(() => ind.remove(), 3000);
                    }})();
                ''')
        mw.taskman.run_on_main(show_text)

    def _start_debug_audio_monitor(self):
        """Start monitoring audio levels for debug display."""
        self._debug_monitor_active = True

        def monitor_thread():
            import audioop
            import time

            try:
                with self.stt._get_microphone() as source:
                    threshold = self.config.stt.energy_threshold

                    while self._debug_monitor_active and self.stt.is_recording:
                        try:
                            buffer = source.stream.read(source.CHUNK)
                            if buffer:
                                energy = audioop.rms(
                                    buffer, source.SAMPLE_WIDTH)
                                self._update_debug_display(energy, threshold)
                        except Exception:
                            break
                        time.sleep(0.05)
            except Exception as e:
                print(f"Debug monitor error: {e}")

        self._debug_thread = threading.Thread(
            target=monitor_thread, daemon=True)
        self._debug_thread.start()

    def _stop_debug_audio_monitor(self):
        """Stop the debug audio monitor."""
        self._debug_monitor_active = False

    # ------------------------------------------------------------------
    # User-facing guidance & status panel
    # ------------------------------------------------------------------
    @staticmethod
    def _rating_label(rating: int) -> str:
        """Chinese label for an Anki ease rating (1-4)."""
        return {
            1: "重来",
            2: "困难",
            3: "良好",
            4: "简单",
        }.get(rating, str(rating))

    def _show_user_panel(self):
        """Inject the hands-free runtime status panel (right side).

        Layout:
          * Title bar: name + 4 mini status dots + collapse/expand toggle
            (top-right only — no bottom collapse button).
          * Body: a "运行状态" lamp area (自动/输入/输出/AI), a "当前发生了
           什么" event area (最近识别 / AI 判断 / 操作结果), and four buttons
           (马上重来 / 明天再来 / 停止朗读 / 关闭自动复习). The old ambiguous
           skip button is gone — its semantics are now split into the two
           explicit buttons above.
        """
        self._user_panel_visible = True
        collapsed = bool(self._user_panel_collapsed)

        # Initial lamp colors/labels are projected from the single source of
        # truth (self._panel_state), so a rebuilt panel reflects the latest
        # real state instead of hardcoded defaults.
        ps0 = self._panel_state
        auto_c, auto_l = _panel_status_lamp("auto", ps0["auto"])
        inp_c, inp_l = _panel_status_lamp("input", ps0["input"])
        out_c, out_l = _panel_status_lamp("output", ps0["output"])
        ai_c, ai_l = _panel_status_lamp("ai", ps0["ai"])
        status_text = ps0["status"]

        # Recognition language label (helps confirm Chinese STT is active).
        _lang_labels = {
            "zh-CN": "中文 zh-CN", "zh": "中文 zh-CN",
            "en-US": "英语 en-US", "en": "英语 en-US",
            "de-DE": "德语 de-DE", "de": "德语 de-DE",
        }
        _stt_cfg = getattr(getattr(self, "config", None), "stt", None)
        stt_lang = getattr(_stt_cfg, "language", None)
        stt_lang_label = _lang_labels.get(stt_lang, stt_lang or "未知")

        def lamp_row(key, color, label):
            return (
                '<div style="display:flex;align-items:center;gap:6px;'
                'margin-bottom:3px;">'
                f'<span id="hf-dot-{key}" style="width:9px;height:9px;'
                f'border-radius:50%;background:{color};display:inline-block;">'
                '</span>'
                f'<span id="hf-lbl-{key}" style="font-size:12px;color:#e6e6e6;">'
                f'{label}</span></div>'
            )

        def mini_dot(key, color):
            return (
                f'<span id="hf-dot-mini-{key}" style="width:7px;height:7px;'
                f'border-radius:50%;background:{color};display:inline-block;">'
                '</span>'
            )

        body_display = "none" if collapsed else "block"
        toggle_text = "展开" if collapsed else "折叠"

        html = f'''
            <div style="padding:8px 10px;background:#222a38;border-bottom:1px solid #2c3340;border-radius:10px 10px 0 0;display:flex;justify-content:space-between;align-items:center;gap:8px;cursor:pointer;" onclick="pycmd('hf_toggle_panel')">
                <span style="font-weight:bold;color:#7fd1ff;font-size:13px;">🎧 Hands-Free</span>
                <span style="display:flex;gap:5px;align-items:center;">
                    {mini_dot("auto", auto_c)}
                    {mini_dot("input", inp_c)}
                    {mini_dot("output", out_c)}
                    {mini_dot("ai", ai_c)}
                </span>
                <span id="hf-up-toggle" style="color:#88a;font-size:11px;white-space:nowrap;">{toggle_text}</span>
            </div>
            <div id="hf-up-body" style="padding:10px 12px;display:{body_display};">
                <div id="hf-up-status" style="background:#0e63ff22;border-left:3px solid #0e63ff;padding:6px 8px;border-radius:4px;margin-bottom:8px;font-weight:bold;">状态：{status_text}</div>
                <div style="font-size:11px;color:#9aa4b2;margin-bottom:8px;">识别语言：{stt_lang_label}</div>

                <div style="color:#9aa4b2;font-size:11px;margin-bottom:3px;">运行状态</div>
                <div style="background:#0e63ff11;border:1px solid #2c3340;border-radius:6px;padding:6px 8px;margin-bottom:8px;">
                    {lamp_row("auto", auto_c, "自动：" + auto_l)}
                    {lamp_row("input", inp_c, "输入：" + inp_l)}
                    {lamp_row("output", out_c, "输出：" + out_l)}
                    {lamp_row("ai", ai_c, "AI：" + ai_l)}
                </div>

                <div style="color:#9aa4b2;font-size:11px;margin-bottom:3px;">当前发生了什么</div>
                <div style="margin-bottom:8px;font-size:12px;line-height:1.6;">
                    最近识别：<span id="hf-up-heard" style="color:#7CFFB2;">—</span><br>
                    AI 判断：<span id="hf-up-ai" style="color:#FFD479;">—</span><br>
                    操作结果：<span id="hf-up-action" style="color:#7fd1ff;">—</span>
                </div>

                <div style="display:flex;flex-wrap:wrap;gap:6px;">
                    <button onclick="pycmd('hf_again')" title="按 Anki 的“重来 / Again”：这张卡很快再来（不是搁置）" style="flex:1;min-width:80px;padding:6px;border:none;border-radius:6px;background:#e67e22;color:#fff;cursor:pointer;font-size:12px;">马上重来</button>
                    <button onclick="pycmd('hf_bury')" title="搁置当前卡，今天不再出现，之后再复习" style="flex:1;min-width:80px;padding:6px;border:none;border-radius:6px;background:#8e6c00;color:#fff;cursor:pointer;font-size:12px;">明天再来</button>
                </div>
                <div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:6px;">
                    <button onclick="pycmd('hf_stop_tts')" title="只停止当前朗读的声音，不退出 Hands-Free" style="flex:1;min-width:60px;padding:6px;border:none;border-radius:6px;background:#555;color:#fff;cursor:pointer;font-size:12px;">停止朗读</button>
                </div>
                <div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:6px;">
                    <button onclick="pycmd('hf_close')" title="退出 Hands-Free 自动复习，回到普通 Anki（不是暂停）" style="flex:1 1 100%;padding:6px;border:none;border-radius:6px;background:#e74c3c;color:#fff;cursor:pointer;font-size:12px;">关闭自动复习</button>
                </div>
            </div>
        '''

        def show_panel():
            if not (mw and mw.web):
                return
            js = (
                '(function(){'
                'let old=document.getElementById("hf-user-panel");'
                'if(old)old.remove();'
                'let panel=document.createElement("div");'
                'panel.id="hf-user-panel";'
                'panel.style.cssText="position:fixed;top:10px;right:10px;'
                'width:300px;max-height:90vh;overflow-y:auto;'
                'background:rgba(20,24,33,0.95);color:#e6e6e6;font-size:13px;'
                'line-height:1.5;border-radius:10px;z-index:9997;'
                'box-shadow:0 4px 20px rgba(0,0,0,0.5);border:1px solid #2c3340;";'
                'panel.innerHTML=' + repr(html) + ';'
                'document.body.appendChild(panel);'
                '})();'
            )
            mw.web.eval(js)
        mw.taskman.run_on_main(show_panel)

    def _hide_user_panel(self):
        """Remove the hands-free guidance/status panel."""
        self._user_panel_visible = False

        def hide_panel():
            if mw and mw.web:
                mw.web.eval(
                    'document.getElementById("hf-user-panel")?.remove();')
        mw.taskman.run_on_main(hide_panel)

    def _update_user_panel(self, status=None, heard=None, ai=None, action=None,
                           auto_state=None, input_state=None,
                           output_state=None, ai_state=None):
        """Update the runtime status panel.

        Only the provided fields are changed; unprovided fields keep their
        previous value (stored in ``self._panel_state``). The ``*_state``
        arguments drive the colored status lamps; ``status``/``heard``/
        ``ai``/``action`` are the text fields. All text is written via
        ``textContent`` (through ``_js_escape``) so user-supplied content can
        never break the injected JS.

        ``self._panel_state`` is the single source of truth: it is always
        updated first, even if the panel is not currently visible. The DOM is
        only a projection of this state, so a hidden / not-yet-built / rebuilt
        panel must never cause the latest status to be dropped.
        """
        # 1) Always persist to the single source of truth first.
        ps = self._panel_state
        if auto_state is not None:
            ps["auto"] = auto_state
        if input_state is not None:
            ps["input"] = input_state
        if output_state is not None:
            ps["output"] = output_state
        if ai_state is not None:
            ps["ai"] = ai_state
        if status is not None:
            ps["status"] = status
        if heard is not None:
            ps["heard"] = heard
        if ai is not None:
            ps["ai_text"] = ai
        if action is not None:
            ps["action"] = action

        # 2) Only the DOM projection is gated by visibility.
        if not self._user_panel_visible:
            return

        js = self._panel_status_js()

        def update():
            if mw and mw.web:
                mw.web.eval(js)
        mw.taskman.run_on_main(update)

    def _panel_status_js(self):
        """Build the JS that repaints the status lamps + event fields.

        Reads ``self._panel_state`` so unprovided fields are preserved between
        updates. Lamp colors are constant hex strings; all user-supplied text
        goes through ``_js_escape`` and is written via ``textContent``.
        """
        ps = self._panel_state
        auto_c, auto_l = _panel_status_lamp("auto", ps["auto"])
        inp_c, inp_l = _panel_status_lamp("input", ps["input"])
        out_c, out_l = _panel_status_lamp("output", ps["output"])
        ai_c, ai_l = _panel_status_lamp("ai", ps["ai"])

        def dot(key, color):
            # Update both the body dot and the header mini dot.
            return (
                f'var d=document.getElementById("hf-dot-{key}");'
                f'if(d)d.style.background="{color}";'
                f'var dm=document.getElementById("hf-dot-mini-{key}");'
                f'if(dm)dm.style.background="{color}";'
            )

        def lbl(key, text):
            return (
                f'var t=document.getElementById("hf-lbl-{key}");'
                f'if(t)t.textContent="{_js_escape(text)}";'
            )

        js = "(function(){"
        js += dot("auto", auto_c) + dot("input", inp_c)
        js += dot("output", out_c) + dot("ai", ai_c)
        js += lbl("auto", "自动：" + auto_l)
        js += lbl("input", "输入：" + inp_l)
        js += lbl("output", "输出：" + out_l)
        js += lbl("ai", "AI：" + ai_l)
        js += (f'var s=document.getElementById("hf-up-status");'
               f'if(s)s.textContent="状态：{_js_escape(ps["status"])}";')
        js += (f'var h=document.getElementById("hf-up-heard");'
               f'if(h)h.textContent="{_js_escape(ps["heard"])}";')
        js += (f'var a=document.getElementById("hf-up-ai");'
               f'if(a)a.textContent="{_js_escape(ps["ai_text"])}";')
        js += (f'var ac=document.getElementById("hf-up-action");'
               f'if(ac)ac.textContent="{_js_escape(ps["action"])}";')
        js += "})();"
        return js

    def _set_panel_collapsed(self, collapsed: bool):
        """Collapse or expand the panel body via JS."""
        self._user_panel_collapsed = bool(collapsed)
        label = "展开" if collapsed else "折叠"

        def apply():
            if mw and mw.web:
                mw.web.eval(
                    '(function(){'
                    'let b=document.getElementById("hf-up-body");'
                    f'if(b)b.style.display={("none" if collapsed else "block")!r};'
                    'let t=document.getElementById("hf-up-toggle");'
                    f'if(t)t.textContent={label!r};'
                    '})();')
        mw.taskman.run_on_main(apply)

    def _toggle_user_panel(self):
        """Toggle collapsed state of the user panel."""
        self._set_panel_collapsed(not self._user_panel_collapsed)

    def _show_debug_panel(self):
        """Show the debug terminal panel on the left side of the screen."""
        self._debug_panel_visible = True

        def show_panel():
            if mw and mw.web:
                mw.web.eval('''
                    (function() {
                        // Remove old panel if exists
                        let old = document.getElementById("hf-debug-terminal");
                        if (old) old.remove();
                        
                        let panel = document.createElement("div");
                        panel.id = "hf-debug-terminal";
                        panel.style.cssText = `
                            position: fixed;
                            left: 10px;
                            top: 10px;
                            bottom: 10px;
                            width: 350px;
                            background: rgba(0, 0, 0, 0.95);
                            color: #00ff00;
                            font-family: 'Monaco', 'Menlo', 'Ubuntu Mono', monospace;
                            font-size: 11px;
                            border-radius: 8px;
                            z-index: 9998;
                            display: flex;
                            flex-direction: column;
                            border: 1px solid #333;
                            box-shadow: 0 4px 20px rgba(0,0,0,0.5);
                        `;
                        
                        // Header
                        let header = document.createElement("div");
                        header.style.cssText = "padding:10px 15px;background:#1a1a1a;border-bottom:1px solid #333;border-radius:8px 8px 0 0;display:flex;justify-content:space-between;align-items:center;";
                        header.innerHTML = '<span style="color:#fff;font-weight:bold;">🔧 Hands-Free Debug</span><span style="color:#666;font-size:10px;">Press ESC to close</span>';
                        panel.appendChild(header);
                        
                        // Log container
                        let logs = document.createElement("div");
                        logs.id = "hf-debug-logs";
                        logs.style.cssText = "flex:1;overflow-y:auto;padding:10px;line-height:1.6;";
                        panel.appendChild(logs);
                        
                        // Status bar
                        let status = document.createElement("div");
                        status.id = "hf-debug-status";
                        status.style.cssText = "padding:8px 15px;background:#1a1a1a;border-top:1px solid #333;border-radius:0 0 8px 8px;font-size:10px;color:#666;";
                        status.innerHTML = 'Ready';
                        panel.appendChild(status);
                        
                        document.body.appendChild(panel);
                    })();
                ''')
        mw.taskman.run_on_main(show_panel)

    def _hide_debug_panel(self):
        """Hide the debug terminal panel."""
        self._debug_panel_visible = False

        def hide_panel():
            if mw and mw.web:
                mw.web.eval(
                    'document.getElementById("hf-debug-terminal")?.remove();')
        mw.taskman.run_on_main(hide_panel)

    def _append_debug_log(self, timestamp: str, level: str, message: str):
        """Append a log entry to the debug panel."""
        # Color mapping for different log levels
        colors = {
            "info": "#888",
            "success": "#27ae60",
            "warning": "#f39c12",
            "error": "#e74c3c",
            "ai": "#9b59b6",
            "tts": "#3498db",
            "stt": "#1abc9c",
            "scoring": "#e67e22"
        }

        color = colors.get(level, "#888")

        # Escape message for JS
        escaped = message.replace("\\", "\\\\").replace(
            '"', '\\"').replace("'", "\\'")
        escaped = escaped.replace("\n", "<br>").replace("\r", "")

        # Icon mapping
        icons = {
            "info": "ℹ️",
            "success": "✅",
            "warning": "⚠️",
            "error": "❌",
            "ai": "🤖",
            "tts": "🔊",
            "stt": "🎤",
            "scoring": "📊"
        }
        icon = icons.get(level, "•")

        def append_log():
            if mw and mw.web:
                mw.web.eval(f'''
                    (function() {{
                        let logs = document.getElementById("hf-debug-logs");
                        if (!logs) return;
                        
                        let entry = document.createElement("div");
                        entry.style.cssText = "margin-bottom:6px;padding:4px 0;border-bottom:1px solid #222;";
                        entry.innerHTML = '<span style="color:#555;">[{timestamp}]</span> <span>{icon}</span> <span style="color:{color};">{escaped}</span>';
                        logs.appendChild(entry);
                        
                        // Auto-scroll to bottom
                        logs.scrollTop = logs.scrollHeight;
                        
                        // Update status
                        let status = document.getElementById("hf-debug-status");
                        if (status) status.innerHTML = 'Last: {timestamp} - {level}';
                    }})();
                ''')
        mw.taskman.run_on_main(append_log)

    def _update_debug_display(self, level: int, threshold: int):
        """Update the debug audio display."""
        def update():
            if mw and mw.web:
                # Calculate percentage (cap at 4000)
                pct = min(level / 4000 * 100, 100)
                color = "#27ae60" if level > threshold else "#e74c3c"

                mw.web.eval(f'''
                    (function() {{
                        let levelSpan = document.getElementById("hf-audio-level");
                        let levelBar = document.getElementById("hf-level-bar");
                        let history = document.getElementById("hf-level-history");
                        
                        if (levelSpan) levelSpan.textContent = "{level}";
                        if (levelBar) {{
                            levelBar.style.width = "{pct}%";
                            levelBar.style.background = "{color}";
                        }}
                        
                        // Add to history graph
                        if (history) {{
                            let bar = document.createElement("div");
                            bar.style.cssText = "flex:1;min-width:2px;max-width:4px;background:{color};height:" + Math.max(2, {pct} * 0.6) + "%;align-self:flex-end;";
                            history.appendChild(bar);
                            
                            // Keep only last 50 bars
                            while (history.children.length > 50) {{
                                history.removeChild(history.firstChild);
                            }}
                        }}
                    }})();
                ''')
        mw.taskman.run_on_main(update)

    def _parse_voice_rating(self, text: str) -> Optional[int]:
        """
        Parse a voice rating from text.

        Recognizes numbers 1-4 in various forms:
        - Digits: "1", "2", "3", "4"
        - English words: "one", "two", "three", "four"
        - German words: "eins", "zwei", "drei", "vier"
        - Rating names: "again", "hard", "good", "easy"
        - German names: "nochmal", "schwer", "gut", "leicht"
        - Chinese digits: "一/二/三/四" (and formal "壹/贰/叁/肆")
        - Chinese rating names: "再来/不会/困难/好/简单/..." (see maps below)

        Chinese has no whitespace, so in addition to exact/token matching we
        also do a substring match with a boundary guard (a CJK keyword only
        counts when it sits at a string edge or next to a non-CJK char) to
        avoid over-triggering inside unrelated words (e.g. "很好用" should not
        score 3 just because it contains "好"). Single-char Chinese digits are
        further guarded so they only fire on short text or with context such
        as "打三分" / "我选四".

        Returns:
            Rating 1-4 or None if not recognized
        """
        if not text:
            return None

        text = text.strip()
        low = text.lower()

        # --- 1) Exact + whitespace-token match (case-insensitive) ---
        rating_map = {
            # Digits
            "1": 1, "2": 2, "3": 3, "4": 4,
            # English words
            "one": 1, "two": 2, "three": 3, "four": 4,
            # German words
            "eins": 1, "zwei": 2, "drei": 3, "vier": 4,
            # English rating names
            "again": 1, "hard": 2, "good": 3, "easy": 4,
            # German rating names
            "nochmal": 1, "schwer": 2, "gut": 3, "leicht": 4,
            # Common mishearings
            "won": 1, "to": 2, "too": 2, "for": 4,
            # Chinese formal digits
            "壹": 1, "贰": 2, "叁": 3, "肆": 4,
            # Chinese rating names (phrases / multi-char)
            "再来": 1, "重来": 1, "不会": 1, "忘了": 1,
            "困难": 2, "模糊": 2, "有点会": 2,
            "好": 3, "会": 3, "正确": 3, "记得": 3,
            "简单": 4, "容易": 4, "太简单": 4, "熟练": 4,
            # Single-char Chinese digits
            "一": 1, "二": 2, "三": 3, "四": 4,
        }

        if low in rating_map:
            return rating_map[low]

        for tok in low.split():
            if tok in rating_map:
                return rating_map[tok]

        # --- 2) Chinese rating-name substring with boundary guard ---
        # Boundary = at string edge OR adjacent char is not CJK. This prevents
        # e.g. "好" inside "很好用" from matching, while still matching "好"
        # alone or "这个太简单" (简单 at end).
        def _is_cjk(ch: str) -> bool:
            return "一" <= ch <= "鿿"

        rating_substrings = [
            ("太简单", 4), ("有点会", 2), ("重来", 1), ("不会", 1),
            ("忘了", 1), ("再来", 1), ("困难", 2), ("模糊", 2),
            ("正确", 3), ("记得", 3), ("简单", 4), ("容易", 4),
            ("熟练", 4), ("难", 2), ("好", 3), ("会", 3),
        ]
        for kw, rating in rating_substrings:
            idx = low.find(kw)
            if idx < 0:
                continue
            # Multi-char phrases (e.g. "太简单", "不会") are specific enough to
            # match anywhere in the utterance.
            if len(kw) >= 2:
                return rating
            # Single-char keywords (好/会/难) only fire when not enclosed by
            # other CJK chars, to avoid e.g. "很好用" being scored 3.
            prev_ok = idx == 0 or not _is_cjk(low[idx - 1])
            end = idx + 1
            nxt_ok = end >= len(low) or not _is_cjk(low[end])
            if prev_ok and nxt_ok:
                return rating

        # --- 3) Single-char Chinese digits with context guard ---
        # Avoid firing on e.g. "不是三" (no context). Only trigger when the
        # text is very short or contains a context word like 分/给/选/打/张.
        digit_map = {"一": 1, "二": 2, "三": 3, "四": 4}
        digit_context = set("分给选打张我这你")
        for d, rating in digit_map.items():
            if d in low:
                if len(low) <= 2 or any(c in digit_context for c in low):
                    return rating

        return None

    def _parse_voice_command(self, text: str) -> Optional[str]:
        """
        Parse voice commands from text using configurable word lists.

        Returns:
            Command name ("stop", "skip", "next", "disable") or None
        """
        if not text:
            return None

        text = text.lower().strip()
        words = set(text.split())

        # Get configurable word lists from config
        vc = self.config.voice_commands

        stop_words = set(w.strip().lower()
                         for w in vc.stop_words.split(",") if w.strip())
        skip_words = set(w.strip().lower()
                         for w in vc.skip_words.split(",") if w.strip())
        next_words = set(w.strip().lower()
                         for w in vc.next_words.split(",") if w.strip())
        disable_words = set(w.strip().lower()
                            for w in vc.disable_words.split(",") if w.strip())

        if words & disable_words:
            return "disable"
        if words & stop_words:
            return "stop"
        if words & skip_words:
            return "skip"
        if words & next_words:
            return "next"

        return None

    def _parse_natural_language_rating(
        self, text: str, answer_is_shown: bool = False
    ) -> Optional[int]:
        """Fallback: ask the LLM to map free-form speech to an Anki rating.

        Returns 1-4 only when the LLM is confident the user meant to rate;
        otherwise returns ``None`` so the original flow continues. Requires the
        ``natural_language_rating_enabled`` config flag and a usable LLM key.
        """
        if not self.config.scoring.natural_language_rating_enabled:
            return None
        if not text:
            return None

        self.debug_log(
            f"Natural rating classifier: text='{text}' "
            f"answer_is_shown={answer_is_shown}", "info")
        self._nl_panel_updated = False
        # Mark the AI lamp as "thinking" before the (potentially slow) LLM call.
        self._update_user_panel(ai_state="thinking", ai="AI 判断：正在判断…")
        try:
            result = self.scoring.classify_rating_intent(
                text, answer_is_shown=answer_is_shown)
        except Exception as e:  # noqa: BLE001 - never break the review loop
            self.debug_log(f"Natural rating classifier error: {e}", "error")
            self._update_user_panel(
                ai="AI 判断：调用失败（网络/配置）", ai_state="error")
            self._nl_panel_updated = True
            return None

        if not result:
            self.debug_log("Natural rating ignored: no result", "info")
            self._update_user_panel(
                ai="AI 判断：未识别为评分意图", ai_state="ignored")
            self._nl_panel_updated = True
            return None

        intent = result.get("intent")
        rating = result.get("rating")
        confidence = result.get("confidence", 0.0)
        self.debug_log(
            f"Natural rating classifier result: intent={intent} "
            f"rating={rating} confidence={confidence}", "info")

        if (intent == "rate"
                and rating in (1, 2, 3, 4)
                and isinstance(confidence, (int, float))
                and confidence >= self.config.scoring.natural_language_rating_threshold):
            self.debug_log(f"Natural rating applied: {rating}", "info")
            self._update_user_panel(
                ai=f"AI 判断：判定为 {rating} {self._rating_label(rating)}"
                   f"（置信度 {confidence:.2f}）",
                ai_state="ready")
            self._nl_panel_updated = True
            return int(rating)

        self.debug_log(
            f"Natural rating ignored: intent={intent} "
            f"confidence={confidence}", "info")
        self._update_user_panel(
            ai=f"AI 判断：intent={intent} confidence={confidence:.2f}"
               f"（未达评分阈值，当作答题）",
            ai_state="ignored")
        self._nl_panel_updated = True
        return None

    def _apply_rating(self, rating: int, token=None, card_id=None):
        """Apply the rating to the current card.

        When ``token``/``card_id`` are supplied (auto-flow), the destructive
        rating is only applied if the session is still valid AND the reviewer
        is still showing the exact card this thread processed. Re-checked
        inside the main-thread closure too, since the card may change between
        the background guard and execution.
        """
        if token is not None and not self._card_bound(token, card_id):
            self.debug_log(
                f"Rating {rating} skipped: card #{card_id} no longer current.",
                "warning")
            return
        self._update_user_panel(
            action=f"已按：{self._rating_label(rating)}",
            status=f"已按：{self._rating_label(rating)}",
            ai_state="ready")

        def do_rating():
            if (mw.reviewer is None or mw.reviewer.card is None
                    or mw.state != "review"):
                return
            # Re-check binding inside the main-thread closure.
            if card_id is not None and mw.reviewer.card.id != card_id:
                return
            # First show the answer (required by Anki)
            self._reviewer_show_answer()
            # Then apply the rating
            self._reviewer_answer_card(rating)

        mw.taskman.run_on_main(do_rating)

    def _apply_rating_after_answer(self, rating: int, token=None, card_id=None):
        """Apply the rating when answer is already shown."""
        if token is not None and not self._card_bound(token, card_id):
            self.debug_log(
                f"Rating {rating} skipped: card #{card_id} no longer current.",
                "warning")
            return
        self._update_user_panel(
            action=f"已按：{self._rating_label(rating)}",
            status=f"已按：{self._rating_label(rating)}",
            ai_state="ready")

        def do_rating():
            if (mw.reviewer is None or mw.reviewer.card is None
                    or mw.state != "review"):
                return
            # Re-check binding inside the main-thread closure.
            if card_id is not None and mw.reviewer.card.id != card_id:
                return
            # Answer is already shown, just apply rating
            self._reviewer_answer_card(rating)

        mw.taskman.run_on_main(do_rating)

    def _reviewer_show_answer(self):
        """Show the answer via the most compatible Anki Reviewer API.

        Prefers the public ``showAnswer()`` wrapper (stable across Anki
        versions) and falls back to the private ``_showAnswer()`` for
        builds where the public wrapper is unavailable.
        """
        if not (mw.reviewer and mw.reviewer.card and mw.state == "review"):
            return
        for method in ("showAnswer", "_showAnswer"):
            fn = getattr(mw.reviewer, method, None)
            if fn is None:
                continue
            try:
                fn()
                return
            except Exception as exc:  # defensive: never crash the flow
                print(f"[Hands-Free] showAnswer() via {method} failed: {exc}")
        print("[Hands-Free] Could not show answer via Anki Reviewer API")

    def _reviewer_answer_card(self, rating: int):
        """Answer the current card via the most compatible Reviewer API.

        Prefers the public ``answerCard(ease)`` wrapper and falls back to
        the private ``_answerCard(ease)``.
        """
        if not (mw.reviewer and mw.reviewer.card and mw.state == "review"):
            return
        for method in ("answerCard", "_answerCard"):
            fn = getattr(mw.reviewer, method, None)
            if fn is None:
                continue
            try:
                fn(rating)
                return
            except Exception as exc:  # defensive: never crash the flow
                print(f"[Hands-Free] answerCard() via {method} failed: {exc}")
        print("[Hands-Free] Could not answer card via Anki Reviewer API")

    def _show_answer(self):
        """Show the answer in the reviewer."""
        self._reviewer_show_answer()

    def _handle_error(self, error_message: str):
        """Handle an error by stopping hands-free mode."""
        def show_error():
            self.stop()
            showWarning(
                f"Hands-Free mode encountered an error and has been disabled:\n\n{error_message}\n\n"
                "Please check your settings and try again."
            )

        mw.taskman.run_on_main(show_error)

    def _mark_again(self, token=None, card_id=None):
        """Grade the current card as Anki 'Again' (ease 1).

        Mirrors pressing the Anki "重来 / Again" button: the card comes back
        soon (it is NOT buried). If the answer is not yet revealed, show it
        first (Anki requires this before grading), then answer with ease 1.
        When ``token``/``card_id`` are supplied (auto-flow), the action is
        skipped unless the session is still valid and bound to that exact card.
        """
        if token is not None and not self._card_bound(token, card_id):
            self.debug_log(
                "马上重来 skipped: card no longer current (stale thread).",
                "warning")
            return
        self._update_user_panel(
            action="已按：重来", status="已标记重来", ai_state="ready")

        def do_again():
            if not (mw.reviewer and mw.reviewer.card
                    and mw.state == "review"):
                return
            # Re-check binding inside the main-thread closure.
            if card_id is not None and mw.reviewer.card.id != card_id:
                return
            # Reveal the answer first if we're still on the question side.
            if getattr(mw.reviewer, "state", None) == "question":
                self._reviewer_show_answer()
            self._reviewer_answer_card(1)

        mw.taskman.run_on_main(do_again)

    def _bury_card(self, token=None, card_id=None):
        """Bury the current card so it won't appear again today ('明天再来').
        When ``token``/``card_id`` are supplied (auto-flow), the bury is
        skipped unless the session is still valid and bound to that exact card,
        so a stale thread can't bury the wrong card.
        """
        if token is not None and not self._card_bound(token, card_id):
            self.debug_log(
                "明天再来 skipped: card no longer current (stale thread).",
                "warning")
            return
        self._update_user_panel(
            action="已明天再来（搁置）",
            status="已搁置当前卡，今天不再出现",
            ai_state="ready")

        def do_bury():
            if mw.reviewer.card and mw.state == "review":
                # Re-check binding inside the main-thread closure.
                if card_id is not None and mw.reviewer.card.id != card_id:
                    return
                mw.reviewer.bury_current_card()

        mw.taskman.run_on_main(do_bury)

    def _get_localized_prompt(self, key: str) -> str:
        """Get a localized prompt based on TTS language."""
        is_german = self.config.tts.language == "de"

        prompts = {
            "your_answer": ("Deine Antwort?", "Your answer?"),
            "didnt_catch": ("Das habe ich nicht verstanden. Zeige die Antwort.", "I didn't catch that. Showing the answer."),
            "answer_was": ("Die Antwort war:", "The answer was:"),
            "grading_error": ("Bewertungsfehler. Überspringe Karte.", "Grading error. Skipping card."),
            "error_skip": ("Fehler aufgetreten. Überspringe Karte.", "Error occurred. Skipping card."),
            "say_rating_or_skip": (
                "Sage eins bis vier zum Bewerten, oder schweige zum Überspringen.",
                "Say one to four to rate, or stay silent to skip."
            ),
            "skipping": ("Überspringe.", "Skipping."),
        }

        german, english = prompts.get(key, ("", ""))
        return german if is_german else english

    def _get_rating_announcement(self, rating: int) -> str:
        """Get audio announcement for rating. Uses custom phrases if set, otherwise defaults."""
        import random
        is_german = self.config.tts.language == "de"

        # Check for custom phrases first
        custom_phrases = self._get_custom_phrases(rating, is_german)
        if custom_phrases:
            return random.choice(custom_phrases)

        # Default variations for each rating in each language
        if is_german:
            variations = {
                1: [
                    "Nochmal. Lass uns das wiederholen.",
                    "Nochmal. Das üben wir nochmal.",
                    "Nochmal. Kein Problem, wir versuchen es nochmal.",
                    "Nochmal. Das kriegen wir hin.",
                    "Nochmal. Noch eine Runde.",
                    "Nochmal. Übung macht den Meister.",
                    "Nochmal. Bleib dran!",
                    "Nochmal. Das schaffen wir.",
                    "Nochmal. Wir wiederholen das.",
                    "Nochmal. Gleich nochmal versuchen.",
                ],
                2: [
                    "Schwer. Das war knapp.",
                    "Schwer. Fast richtig.",
                    "Schwer. Du warst nah dran.",
                    "Schwer. Ein Teil war richtig.",
                    "Schwer. Guter Versuch.",
                    "Schwer. Das wird noch.",
                    "Schwer. Weiter so.",
                    "Schwer. Du bist auf dem richtigen Weg.",
                    "Schwer. Nicht schlecht.",
                    "Schwer. Das kommt noch.",
                ],
                3: [
                    "Gut! Richtig!",
                    "Gut! Super gemacht!",
                    "Gut! Toll!",
                    "Gut! Weiter so!",
                    "Gut! Genau richtig!",
                    "Gut! Prima!",
                    "Gut! Gut gemacht!",
                    "Gut! Sehr schön!",
                    "Gut! Klasse!",
                    "Gut! Das sitzt!",
                ],
                4: [
                    "Leicht! Perfekt!",
                    "Leicht! Ausgezeichnet!",
                    "Leicht! Hervorragend!",
                    "Leicht! Das war einfach!",
                    "Leicht! Fantastisch!",
                    "Leicht! Wie im Schlaf!",
                    "Leicht! Meisterhaft!",
                    "Leicht! Das kannst du!",
                    "Leicht! Einwandfrei!",
                    "Leicht! Spitze!",
                ],
            }
        else:
            variations = {
                1: [
                    "Again. Let's review this one.",
                    "Again. We'll practice this more.",
                    "Again. No worries, let's try again.",
                    "Again. We'll get it next time.",
                    "Again. One more round.",
                    "Again. Practice makes perfect.",
                    "Again. Keep at it!",
                    "Again. We've got this.",
                    "Again. Let's repeat that.",
                    "Again. Once more.",
                ],
                2: [
                    "Hard. That was close.",
                    "Hard. Almost there.",
                    "Hard. You were close.",
                    "Hard. Partially correct.",
                    "Hard. Good try.",
                    "Hard. Getting there.",
                    "Hard. Keep going.",
                    "Hard. On the right track.",
                    "Hard. Not bad.",
                    "Hard. You're improving.",
                ],
                3: [
                    "Good! Correct!",
                    "Good! Nice work!",
                    "Good! Well done!",
                    "Good! Keep it up!",
                    "Good! That's right!",
                    "Good! Great job!",
                    "Good! Nicely done!",
                    "Good! You got it!",
                    "Good! Solid answer!",
                    "Good! That's it!",
                ],
                4: [
                    "Easy! Perfect!",
                    "Easy! Excellent!",
                    "Easy! Outstanding!",
                    "Easy! That was easy!",
                    "Easy! Fantastic!",
                    "Easy! Like a pro!",
                    "Easy! Masterful!",
                    "Easy! You nailed it!",
                    "Easy! Flawless!",
                    "Easy! Brilliant!",
                ],
            }

        phrases = variations.get(rating, [""])
        return random.choice(phrases)

    def _get_custom_phrases(self, rating: int, is_german: bool) -> list:
        """Get custom phrases for a rating if configured."""
        ann = self.config.announcement

        # Map rating to config field
        if is_german:
            phrase_map = {
                1: ann.phrases_again_de,
                2: ann.phrases_hard_de,
                3: ann.phrases_good_de,
                4: ann.phrases_easy_de,
            }
        else:
            phrase_map = {
                1: ann.phrases_again_en,
                2: ann.phrases_hard_en,
                3: ann.phrases_good_en,
                4: ann.phrases_easy_en,
            }

        custom_text = phrase_map.get(rating, "")
        if not custom_text or not custom_text.strip():
            return []

        # Split by newlines, filter empty lines
        phrases = [p.strip()
                   for p in custom_text.strip().split("\n") if p.strip()]
        return phrases

    def _show_rating_indicator(self, rating: int):
        """Show a visual indicator of the rating."""
        # Check if display is enabled
        if not self.config.display.show_rating_indicator:
            return
            
        colors = {
            1: "#e74c3c",  # Red - Again
            2: "#e67e22",  # Orange - Hard
            3: "#27ae60",  # Green - Good
            4: "#3498db",  # Blue - Easy
        }
        labels = {
            1: "1 - Again",
            2: "2 - Hard",
            3: "3 - Good",
            4: "4 - Easy",
        }

        color = colors.get(rating, "#95a5a6")
        label = labels.get(rating, "")

        def show_indicator():
            if mw and mw.web:
                mw.web.eval(f'''
                    (function() {{
                        let ind = document.getElementById("hf-rating-indicator");
                        if (!ind) {{
                            ind = document.createElement("div");
                            ind.id = "hf-rating-indicator";
                            ind.style.cssText = "position:fixed;top:50%;left:50%;transform:translate(-50%,-50%);padding:30px 50px;border-radius:15px;font-size:32px;font-weight:bold;color:white;z-index:9999;transition:opacity 0.5s;";
                            document.body.appendChild(ind);
                        }}
                        ind.style.backgroundColor = "{color}";
                        ind.innerHTML = "{label}";
                        ind.style.opacity = "1";
                        ind.style.display = "block";
                        
                        setTimeout(function() {{
                            ind.style.opacity = "0";
                            setTimeout(function() {{ ind.style.display = "none"; }}, 500);
                        }}, 1500);
                    }})();
                ''')
        mw.taskman.run_on_main(show_indicator)

    def _show_ocr_disabled_indicator(self, has_images: bool = False):
        """Show a small indicator that OCR is unavailable for images.

        Args:
            has_images: only show when the current card actually contains an
                <img>, so pure-text cards don't mislead the user into thinking
                something is wrong with the card itself.
        """
        # Don't nag on text-only cards: OCR is an optional image aid.
        if not has_images:
            self._hide_ocr_disabled_indicator()
            return

        def show_indicator():
            if mw and mw.web:
                mw.web.eval('''
                    (function() {
                        let ind = document.getElementById("hf-ocr-disabled");
                        if (!ind) {
                            ind = document.createElement("div");
                            ind.id = "hf-ocr-disabled";
                            ind.style.cssText = "position:fixed;top:10px;right:10px;padding:6px 12px;border-radius:6px;font-size:11px;background:rgba(230,126,34,0.9);color:white;z-index:9998;cursor:pointer;box-shadow:0 2px 8px rgba(0,0,0,0.2);";
                            ind.innerHTML = "📷 OCR unavailable for images";
                            ind.title = "Tesseract not detected. Images in cards will be skipped.\\nClick to learn how to install.";
                            ind.onclick = function() {
                                pycmd("hf_show_ocr_help");
                            };
                            document.body.appendChild(ind);
                        }
                        ind.style.display = "block";
                    })();
                ''')
        mw.taskman.run_on_main(show_indicator)

    def _hide_ocr_disabled_indicator(self):
        """Hide the OCR disabled indicator."""
        def hide_indicator():
            if mw and mw.web:
                mw.web.eval('''
                    (function() {
                        let ind = document.getElementById("hf-ocr-disabled");
                        if (ind) {
                            ind.style.display = "none";
                        }
                    })();
                ''')
        mw.taskman.run_on_main(hide_indicator)

    def cleanup(self):
        """Clean up all resources."""
        self.stop()
        self.tts.cleanup()
        self.stt.cleanup()
        self.ocr.cleanup()
        self.scoring.cleanup()
