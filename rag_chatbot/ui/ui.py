import os
import shutil
import json
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
import gradio as gr
from httpx import HTTPError
from dataclasses import dataclass
from typing import Any, ClassVar
from llama_index.core.chat_engine.types import StreamingAgentChatResponse
from .theme import JS_LIGHT_THEME, CSS
from ..pipeline import LocalRAGPipeline
from ..logger import Logger
from ..speech import LocalSpeechRecognizer


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
MEDIA_SUFFIXES = {
    ".mp3",
    ".wav",
    ".m4a",
    ".flac",
    ".ogg",
    ".aac",
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".webm",
    ".m4v",
}
DOCUMENT_SUFFIXES = {
    ".pdf",
    ".docx",
    ".txt",
    ".csv",
    ".xlsx",
    ".md",
    ".json",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".java",
    ".c",
    ".cpp",
    ".h",
    ".hpp",
    ".cs",
    ".go",
    ".rs",
    ".php",
    ".rb",
    ".kt",
    ".swift",
    ".sql",
    ".html",
    ".css",
    ".scss",
    ".sh",
    ".ps1",
    ".yaml",
    ".yml",
    ".toml",
    ".xml",
}
SUPPORTED_SUFFIXES = IMAGE_SUFFIXES | MEDIA_SUFFIXES | DOCUMENT_SUFFIXES
CHAT_FILE_TYPES = sorted(SUPPORTED_SUFFIXES)
MAX_FILE_SIZE = 25 * 1024 * 1024


@dataclass
class DefaultElement:
    DEFAULT_MESSAGE: ClassVar[dict] = {"text": ""}
    DEFAULT_MODEL: str = ""
    DEFAULT_HISTORY: ClassVar[list] = []
    DEFAULT_DOCUMENT: ClassVar[list] = []

    HELLO_MESSAGE: str = "Hi 👋, how can I help you today?"
    SET_MODEL_MESSAGE: str = "You need to choose LLM model 🤖 first!"
    EMPTY_MESSAGE: str = "You need to enter your message!"
    DEFAULT_STATUS: str = "Ready!"
    CONFIRM_PULL_MODEL_STATUS: str = "Confirm Pull Model!"
    PULL_MODEL_SCUCCESS_STATUS: str = "Pulling model 🤖 completed!"
    PULL_MODEL_FAIL_STATUS: str = "Pulling model 🤖 failed!"
    MODEL_NOT_EXIST_STATUS: str = "Model doesn't exist!"
    PROCESS_DOCUMENT_SUCCESS_STATUS: str = "Processing documents 📄 completed!"
    PROCESS_DOCUMENT_EMPTY_STATUS: str = "Empty documents!"
    ANSWERING_STATUS: str = "Answering!"
    COMPLETED_STATUS: str = "Completed!"


class LLMResponse:
    def __init__(self) -> None:
        pass

    def _yield_string(self, message: str):
        for i in range(len(message)):
            time.sleep(0.01)
            yield (
                DefaultElement.DEFAULT_MESSAGE,
                [[None, message[: i + 1]]],
                DefaultElement.DEFAULT_STATUS,
            )

    def welcome(self):
        yield from self._yield_string(DefaultElement.HELLO_MESSAGE)

    def set_model(self):
        yield from self._yield_string(DefaultElement.SET_MODEL_MESSAGE)

    def empty_message(self):
        yield from self._yield_string(DefaultElement.EMPTY_MESSAGE)

    def stream_response(
        self,
        message: str,
        history: list[list[str]],
        response: StreamingAgentChatResponse,
    ):
        answer = []
        for text in response.response_gen:
            answer.append(text)
            yield (
                DefaultElement.DEFAULT_MESSAGE,
                history + [[message, "".join(answer)]],
                DefaultElement.ANSWERING_STATUS,
            )
        yield (
            DefaultElement.DEFAULT_MESSAGE,
            history + [[message, "".join(answer)]],
            DefaultElement.COMPLETED_STATUS,
        )


class LocalChatbotUI:
    def __init__(
        self,
        pipeline: LocalRAGPipeline,
        logger: Logger,
        host: str = "host.docker.internal",
        data_dir: str = "data/data",
        avatar_images: list[str] = ["./assets/user.png", "./assets/bot.png"],
    ):
        self._pipeline = pipeline
        self._logger = logger
        self._host = host
        self._data_dir = os.path.join(os.getcwd(), data_dir)
        if not os.path.exists(self._data_dir):
            os.makedirs(self._data_dir, exist_ok=True)
        self._avatar_images = [
            os.path.join(os.getcwd(), image) for image in avatar_images
        ]
        self._variant = "panel"
        self._llm_response = LLMResponse()
        self._speech_recognizer = LocalSpeechRecognizer()
        self._history_file = Path(os.getcwd()) / "data" / "chat_history.json"
        self._history_file.parent.mkdir(parents=True, exist_ok=True)
        self._histories = self._load_histories()
        self._active_history = self._create_history()

    def _load_histories(self) -> list[dict[str, Any]]:
        if not self._history_file.exists():
            return []
        with self._history_file.open("r", encoding="utf-8") as file:
            histories = json.load(file)
        if not isinstance(histories, list) or not all(
            isinstance(history, dict)
            and isinstance(history.get("id"), str)
            and isinstance(history.get("title"), str)
            and isinstance(history.get("messages"), list)
            for history in histories
        ):
            raise ValueError(f"Invalid chat history format in {self._history_file}")
        changed = False
        unique_histories = {}
        for history in histories:
            if len(history["id"]) != 32 or any(
                character not in "0123456789abcdef" for character in history["id"]
            ):
                history["id"] = uuid.uuid4().hex
                changed = True
            key = json.dumps(
                [history["title"], history["messages"]], ensure_ascii=False
            )
            previous = unique_histories.get(key)
            if previous is None or history.get("updated_at", "") > previous.get(
                "updated_at", ""
            ):
                unique_histories[key] = history
        if len(unique_histories) != len(histories):
            histories = list(unique_histories.values())
            changed = True
        if changed:
            temporary_file = self._history_file.with_suffix(".tmp")
            with temporary_file.open("w", encoding="utf-8") as file:
                json.dump(histories, file, ensure_ascii=False, indent=2)
            temporary_file.replace(self._history_file)
        return histories

    def _save_histories(self) -> None:
        temporary_file = self._history_file.with_suffix(".tmp")
        with temporary_file.open("w", encoding="utf-8") as file:
            json.dump(self._histories, file, ensure_ascii=False, indent=2)
        temporary_file.replace(self._history_file)

    def _history_choices(self) -> list[tuple[str, str]]:
        return [
            (history["title"], history["id"])
            for history in sorted(
                self._histories,
                key=lambda item: item.get("updated_at", ""),
                reverse=True,
            )
        ]

    def _search_histories(self, query: str | None) -> list[tuple[str, str]]:
        query = (query or "").strip().casefold()
        histories = self._histories
        if query:
            histories = [
                history
                for history in histories
                if query in history["title"].casefold()
                or any(
                    query in str(message[0] or "").casefold()
                    for message in history["messages"]
                )
            ]
        return [
            (history["title"], history["id"])
            for history in sorted(
                histories,
                key=lambda item: item.get("updated_at", ""),
                reverse=True,
            )
        ]

    def _create_history(self) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        return {
            "id": uuid.uuid4().hex,
            "title": "New chat",
            "messages": [],
            "updated_at": now,
        }

    def _new_history(self) -> dict[str, Any]:
        history = self._create_history()
        self._histories.append(history)
        self._save_histories()
        return history

    def _save_chat_history(
        self, history_id: str | None, messages: list[list[str | None]]
    ) -> tuple[list[tuple[str, str]], str | None]:
        if not messages:
            return gr.update(
                choices=self._history_choices(), value=history_id
            ), history_id
        history = next(
            (item for item in self._histories if item["id"] == history_id), None
        )
        if history is None:
            history = self._create_history()
            history["id"] = history_id or history["id"]
            self._histories.append(history)
        history["messages"] = messages
        if history["title"] == "New chat":
            first_message = next((message[0] for message in messages if message[0]), "")
            if first_message:
                history["title"] = str(first_message)[:60]
        history["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._save_histories()
        return (
            gr.update(choices=self._history_choices(), value=history["id"]),
            history["id"],
        )

    def _start_new_chat(self):
        history = self._create_history()
        self._pipeline.reset_conversation()
        return (
            DefaultElement.DEFAULT_MESSAGE,
            DefaultElement.DEFAULT_HISTORY,
            gr.update(choices=self._history_choices(), value=None),
            history["id"],
        )

    def _initialize_history_view(self):
        self._histories = self._load_histories()
        history = self._create_history()
        self._pipeline.reset_conversation()
        return (
            DefaultElement.DEFAULT_MESSAGE,
            DefaultElement.DEFAULT_HISTORY,
            gr.update(choices=self._history_choices(), value=None),
            history["id"],
        )

    def _open_chat(self, history_id: str | None):
        if not history_id:
            return (
                DefaultElement.DEFAULT_MESSAGE,
                DefaultElement.DEFAULT_HISTORY,
                None,
            )
        history = next(
            (item for item in self._histories if item["id"] == history_id), None
        )
        if history is None:
            gr.Warning("That conversation is no longer available.")
            return (
                DefaultElement.DEFAULT_MESSAGE,
                DefaultElement.DEFAULT_HISTORY,
                None,
            )
        self._pipeline.reset_conversation()
        return (
            DefaultElement.DEFAULT_MESSAGE,
            history["messages"],
            history["id"],
        )

    def _rename_chat(self, history_id: str | None, title: str | None):
        title = (title or "").strip()
        if not history_id or not title:
            gr.Warning("Select a conversation and enter a name before renaming.")
            return gr.update(), ""
        history = next(
            (item for item in self._histories if item["id"] == history_id), None
        )
        if history is None:
            gr.Warning("The selected conversation no longer exists.")
            return gr.update(), ""
        history["title"] = title[:60]
        history["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._save_histories()
        return gr.update(choices=self._history_choices(), value=history_id), ""

    def _delete_chat(self, history_id: str | None):
        if isinstance(history_id, (list, tuple)):
            history_id = history_id[-1] if history_id else None
        if isinstance(history_id, dict):
            history_id = history_id.get("value") or history_id.get("id")
        if not history_id:
            gr.Warning("Select a conversation to delete.")
            return (
                DefaultElement.DEFAULT_MESSAGE,
                DefaultElement.DEFAULT_HISTORY,
                gr.update(choices=self._history_choices(), value=None),
                None,
            )
        self._histories = [
            history for history in self._histories if history["id"] != history_id
        ]
        self._save_histories()
        self._pipeline.reset_conversation()
        return (
            DefaultElement.DEFAULT_MESSAGE,
            DefaultElement.DEFAULT_HISTORY,
            gr.update(choices=self._history_choices(), value=None),
            None,
        )

    @staticmethod
    def _file_path(file_data: Any) -> str:
        if isinstance(file_data, str):
            return file_data
        if isinstance(file_data, dict):
            path = file_data.get("path") or file_data.get("name")
        else:
            path = getattr(file_data, "path", None) or getattr(file_data, "name", None)
        if not path:
            raise ValueError(f"Unable to determine uploaded file path: {file_data!r}")
        return path

    def _ingest_message_files(self, message: dict[str, Any]) -> None:
        files = message.get("files") or []
        if not files:
            return
        input_files = [
            path
            for file_data in files
            if (path := self._file_path(file_data))
            and Path(path).suffix.lower() in DOCUMENT_SUFFIXES
        ]
        if not input_files:
            return
        self._speech_recognizer.release()
        self._pipeline.store_nodes(input_files=input_files)

    def _message_images(self, message: dict[str, Any]) -> list[str]:
        return [
            path
            for file_data in message.get("files") or []
            if (path := self._file_path(file_data))
            and Path(path).suffix.lower() in IMAGE_SUFFIXES
        ]

    def _message_media(self, message: dict[str, Any]) -> list[str]:
        return [
            path
            for file_data in message.get("files") or []
            if (path := self._file_path(file_data))
            and Path(path).suffix.lower() in MEDIA_SUFFIXES
        ]

    @staticmethod
    def _is_transcription_request(message: str) -> bool:
        return bool(re.search(r"\btransc\w*\b|\bverbatim\b", message, re.IGNORECASE))

    def _validate_message_files(self, message: dict[str, Any]) -> list[str]:
        paths = [self._file_path(file_data) for file_data in message.get("files") or []]
        for file_path in paths:
            path = Path(file_path)
            suffix = path.suffix.lower()
            if suffix not in SUPPORTED_SUFFIXES:
                raise ValueError(
                    f"'{path.name}' is not supported. Upload a document, spreadsheet, "
                    "image, audio, video, or source-code file."
                )
            if not path.is_file():
                raise FileNotFoundError(f"Attachment was not found: {path.name}")
            if path.stat().st_size > MAX_FILE_SIZE:
                raise ValueError(f"'{path.name}' exceeds the 25 MB file-size limit.")
        return paths

    @staticmethod
    def _attachment_summary(paths: list[str]) -> str:
        if not paths:
            return ""
        names = ", ".join(Path(path).name for path in paths)
        return f"\n\nAttachments: {names}"

    @staticmethod
    def _image_generation_prompt(message: str) -> str | None:
        text = message.strip()
        if text.lower() == "/image":
            return ""
        if text.lower().startswith("/image "):
            return text[7:].strip()
        if re.match(
            r"^(?:please\s+)?(?:generate|create|draw|make)\s+(?:it|that)$",
            text,
            re.IGNORECASE,
        ):
            return ""
        match = re.match(
            r"^(?:please\s+)?(?:generate|create|draw|make)\s+(?:me\s+)?"
            r"(?:(?:an?|the|this)\s+)?(?:image|picture|photo|illustration)"
            r"(?:\s+(?:of|showing|for)\s+|\s*:\s*)?(.*)$",
            text,
            re.IGNORECASE,
        )
        return match.group(1).strip() if match else None

    @classmethod
    def _resolve_image_generation_prompt(
        cls, message: str, chatbot: list[list[Any]]
    ) -> str | None:
        prompt = cls._image_generation_prompt(message)
        if prompt is None:
            return None
        if prompt:
            return prompt.strip(" \"'\u2018\u2019\u201c\u201d")

        for chat in reversed(chatbot):
            if not chat or not isinstance(chat[0], str):
                continue
            candidate = chat[0].strip()
            if not candidate or "[Image:" in candidate:
                continue
            if cls._image_generation_prompt(candidate) is not None:
                continue
            return candidate.strip(" \"'\u2018\u2019\u201c\u201d")
        return ""

    def _transcribe_audio(self, audio_input: Any, session_number: int):
        next_session = (session_number or 0) + 1
        if audio_input is None:
            gr.Warning("No new microphone audio was recorded.")
            return {"text": "", "files": []}, "Ready", "", next_session
        if isinstance(audio_input, str) and audio_input.startswith("data:"):
            self._logger.write(
                f"Voice transcription started: payload_chars={len(audio_input)}\n"
            )
        elif isinstance(audio_input, (str, Path)):
            path = Path(audio_input)
            if not path.is_file():
                gr.Warning("The recorded audio file is unavailable.")
                return {"text": "", "files": []}, "Ready", "", next_session
            self._logger.write(
                f"Voice transcription started: file={path.name}, "
                f"bytes={path.stat().st_size}\n"
            )
        else:
            try:
                sample_rate, samples = audio_input
                self._logger.write(
                    f"Voice transcription started: samples={len(samples)}, "
                    f"sample_rate={sample_rate}\n"
                )
            except (TypeError, ValueError) as error:
                self._logger.write(f"Voice input format invalid: {error}\n")
                gr.Warning("The microphone returned an invalid audio recording.")
                return {"text": "", "files": []}, "Ready", "", next_session
        try:
            text = self._speech_recognizer.transcribe(audio_input)
        except (FileNotFoundError, RuntimeError, ValueError, TypeError) as error:
            self._logger.write(f"Voice transcription failed: {error}\n")
            gr.Warning("Voice processing failed. Please try again.")
            return {"text": "", "files": []}, "Ready", "", next_session
        if not text:
            gr.Warning("No speech was detected. Please try recording again.")
        self._logger.write(f"Voice transcription completed: characters={len(text)}\n")
        return {"text": text, "files": []}, "Ready", "", next_session

    def _get_respone(
        self,
        chat_mode: str,
        message: dict[str, Any],
        chatbot: list[list[str, str]],
        history_id: str | None,
        progress=gr.Progress(track_tqdm=True),
    ):
        message = message or {}
        text = (message.get("text") or "").strip()
        try:
            attachment_paths = self._validate_message_files(message)
        except (FileNotFoundError, ValueError) as error:
            yield (
                DefaultElement.DEFAULT_MESSAGE,
                chatbot + [[text or "Attachment", f"Upload failed: {error}"]],
                "Upload failed",
            )
            return

        image_paths = self._message_images(message)
        media_paths = self._message_media(message)
        document_paths = [
            path
            for path in attachment_paths
            if Path(path).suffix.lower() in DOCUMENT_SUFFIXES
        ]
        attachment_summary = self._attachment_summary(attachment_paths)
        display_text = (text or "Review the attached file") + attachment_summary
        generation_prompt = self._resolve_image_generation_prompt(text, chatbot)
        if image_paths:
            prompt = text.strip() or "Describe this image in detail."
            user_message = prompt + attachment_summary
            answer = []
            try:
                for response_text in self._pipeline.describe_image(image_paths, prompt):
                    answer.append(response_text)
                    yield (
                        DefaultElement.DEFAULT_MESSAGE,
                        chatbot + [[user_message, "".join(answer)]],
                        "Analyzing image...",
                    )
            except (FileNotFoundError, RuntimeError, OSError) as error:
                self._logger.write(f"Image analysis failed: {error}\n")
                yield (
                    DefaultElement.DEFAULT_MESSAGE,
                    chatbot + [[user_message, f"Image analysis failed: {error}"]],
                    "Image analysis failed",
                )
                return
            yield (
                DefaultElement.DEFAULT_MESSAGE,
                chatbot + [[user_message, "".join(answer)]],
                DefaultElement.COMPLETED_STATUS,
            )
        elif media_paths:
            yield (
                DefaultElement.DEFAULT_MESSAGE,
                chatbot + [[display_text, None]],
                "Transcribing media...",
            )
            try:
                transcripts = [
                    self._speech_recognizer.transcribe(media_path)
                    for media_path in media_paths
                ]
                transcript = "\n\n".join(
                    f"Transcript from {Path(path).name}:\n{content}"
                    for path, content in zip(media_paths, transcripts)
                    if content
                )
                if not transcript:
                    raise ValueError("No speech could be detected in the media file.")
                if not text or self._is_transcription_request(text):
                    yield (
                        DefaultElement.DEFAULT_MESSAGE,
                        chatbot + [[display_text, transcript]],
                        DefaultElement.COMPLETED_STATUS,
                    )
                    return
                query_text = (
                    f"{transcript}\n\nUser request: "
                    f"{text}"
                )
                self._pipeline.set_chat_mode()
                response = self._pipeline.query(chat_mode, query_text, chatbot)
                for item in self._llm_response.stream_response(
                    display_text, chatbot, response
                ):
                    yield item
            except (FileNotFoundError, RuntimeError, ValueError, OSError) as error:
                self._logger.write(f"Media processing failed: {error}\n")
                yield (
                    DefaultElement.DEFAULT_MESSAGE,
                    chatbot + [[display_text, f"Media processing failed: {error}"]],
                    "Media processing failed",
                )
        elif generation_prompt:
            try:
                yield (
                    DefaultElement.DEFAULT_MESSAGE,
                    chatbot + [[text, None]],
                    "Generating image...",
                )
                output_path = self._pipeline.generate_image(generation_prompt)
                yield (
                    DefaultElement.DEFAULT_MESSAGE,
                    chatbot + [[text, (output_path,)]],
                    "Image generated",
                )
            except (RuntimeError, ValueError, OSError) as error:
                self._logger.write(f"Image generation failed: {error}\n")
                yield (
                    DefaultElement.DEFAULT_MESSAGE,
                    chatbot + [[text, f"Image generation failed: {error}"]],
                    "Image generation failed",
                )
        elif generation_prompt == "":
            yield (
                DefaultElement.DEFAULT_MESSAGE,
                chatbot
                + [
                    [
                        text,
                        "Tell me what you want the image to show, or use "
                        "`/image your description`.",
                    ]
                ],
                "Image prompt required",
            )
        elif self._pipeline.get_model_name() in [None, ""]:
            for m in self._llm_response.set_model():
                yield m
        elif not text and not document_paths:
            for m in self._llm_response.empty_message():
                yield m
        else:
            if document_paths:
                yield (
                    DefaultElement.DEFAULT_MESSAGE,
                    chatbot + [[display_text, None]],
                    "Indexing attachments...",
                )
                try:
                    self._ingest_message_files(message)
                except (OSError, RuntimeError, ValueError) as error:
                    self._logger.write(f"Document processing failed: {error}\n")
                    yield (
                        DefaultElement.DEFAULT_MESSAGE,
                        chatbot
                        + [[display_text, f"Document processing failed: {error}"]],
                        "Document processing failed",
                    )
                    return
            query_text = text or "Summarize the attached file clearly."
            console = sys.stdout
            try:
                self._pipeline.set_auto_mode(query_text)
                self._logger.write("RAG request started from a new chat message.\n")
                sys.stdout = self._logger
                response = self._pipeline.query(chat_mode, query_text, chatbot)
                for m in self._llm_response.stream_response(
                    display_text, chatbot, response
                ):
                    yield m
                self._logger.write("RAG response received.\n")
            except HTTPError as error:
                response = getattr(error, "response", None)
                details = (
                    response.text.strip()
                    if response is not None and response.text.strip()
                    else str(error)
                )
                self._logger.write(f"RAG request failed: {details}\n")
                yield (
                    DefaultElement.DEFAULT_MESSAGE,
                    chatbot + [[display_text, f"Chat request failed: {details}"]],
                    "Model request failed",
                )
            finally:
                sys.stdout = console

    def _get_history_response(
        self,
        chat_mode: str,
        message: dict[str, Any],
        chatbot: list[list[str, str]],
        history_id: str | None,
    ):
        for response_message, response_history, response_status in self._get_respone(
            chat_mode, message, chatbot, history_id
        ):
            yield response_message, response_history, response_status

    def _get_confirm_pull_model(self, model: str):
        if (model in ["gpt-3.5-turbo", "gpt-4"]) or (self._pipeline.check_exist(model)):
            self._change_model(model)
            return (
                gr.update(visible=False),
                gr.update(visible=False),
                DefaultElement.DEFAULT_STATUS,
            )
        return (
            gr.update(visible=True),
            gr.update(visible=True),
            DefaultElement.CONFIRM_PULL_MODEL_STATUS,
        )

    def _pull_model(self, model: str, progress=gr.Progress(track_tqdm=True)):
        if (model not in ["gpt-3.5-turbo", "gpt-4"]) and not (
            self._pipeline.check_exist(model)
        ):
            response = self._pipeline.pull_model(model)
            if response.status_code == 200:
                gr.Info(f"Pulling {model}!")
                for data in response.iter_lines(chunk_size=1):
                    data = json.loads(data)
                    if "completed" in data.keys() and "total" in data.keys():
                        progress(data["completed"] / data["total"], desc="Downloading")
                    else:
                        progress(0.0)
            else:
                gr.Warning(f"Model {model} doesn't exist!")
                return (
                    DefaultElement.DEFAULT_MESSAGE,
                    DefaultElement.DEFAULT_HISTORY,
                    DefaultElement.PULL_MODEL_FAIL_STATUS,
                    DefaultElement.DEFAULT_MODEL,
                )

        return (
            DefaultElement.DEFAULT_MESSAGE,
            DefaultElement.DEFAULT_HISTORY,
            DefaultElement.PULL_MODEL_SCUCCESS_STATUS,
            model,
        )

    def _change_model(self, model: str):
        if model not in [None, ""]:
            self._pipeline.set_model_name(model)
            self._pipeline.set_model()
            self._pipeline.set_engine()
            gr.Info(f"Change model to {model}!")
        return DefaultElement.DEFAULT_STATUS

    def _upload_document(self, document: list[str], list_files: list[str] | dict):
        if document in [None, []]:
            if isinstance(list_files, list):
                return (list_files, DefaultElement.DEFAULT_DOCUMENT)
            else:
                if list_files.get("files", None):
                    return list_files.get("files")
                return document
        else:
            if isinstance(list_files, list):
                return (document + list_files, DefaultElement.DEFAULT_DOCUMENT)
            else:
                if list_files.get("files", None):
                    return document + list_files.get("files")
                return document

    def _reset_document(self):
        self._pipeline.reset_documents()
        gr.Info("Reset all documents!")
        return (
            DefaultElement.DEFAULT_DOCUMENT,
            gr.update(visible=False),
            gr.update(visible=False),
        )

    def _show_document_btn(self, document: list[str]):
        visible = False if document in [None, []] else True
        return (gr.update(visible=visible), gr.update(visible=visible))

    def _processing_document(
        self, document: list[Any], progress=gr.Progress(track_tqdm=True)
    ):
        document = document or []
        if self._host == "host.docker.internal":
            input_files = []
            for file_data in document:
                file_path = self._file_path(file_data)
                dest = os.path.join(self._data_dir, Path(file_path).name)
                shutil.move(src=file_path, dst=dest)
                input_files.append(dest)
            self._speech_recognizer.release()
            self._pipeline.store_nodes(input_files=input_files)
        else:
            self._speech_recognizer.release()
            self._pipeline.store_nodes(
                input_files=[self._file_path(file_data) for file_data in document]
            )
        self._pipeline.set_chat_mode()
        gr.Info("Processing Completed!")
        return (self._pipeline.get_system_prompt(), DefaultElement.COMPLETED_STATUS)

    def _change_system_prompt(self, sys_prompt: str):
        self._pipeline.set_system_prompt(sys_prompt)
        self._pipeline.set_chat_mode()
        gr.Info("System prompt updated!")

    def _undo_chat(self, history: list[list[str, str]]):
        if len(history) > 0:
            history.pop(-1)
            return history
        return DefaultElement.DEFAULT_HISTORY

    def _reset_chat(self):
        self._pipeline.reset_conversation()
        gr.Info("Reset chat!")
        return (
            DefaultElement.DEFAULT_MESSAGE,
            DefaultElement.DEFAULT_HISTORY,
            DefaultElement.DEFAULT_DOCUMENT,
            DefaultElement.DEFAULT_STATUS,
        )

    def _clear_chat(self):
        self._pipeline.clear_conversation()
        gr.Info("Clear chat!")
        return (
            DefaultElement.DEFAULT_MESSAGE,
            DefaultElement.DEFAULT_HISTORY,
            DefaultElement.DEFAULT_STATUS,
        )

    def _show_hide_setting(self, state):
        state = not state
        label = "Hide Setting" if state else "Show Setting"
        return (label, gr.update(visible=state), state)

    def _toggle_history_sidebar(self, state):
        state = not state
        label = "☰ Hide history" if state else "☰ Show history"
        return label, gr.update(visible=state), state

    def _welcome(self):
        for m in self._llm_response.welcome():
            yield m

    def build(self):
        with gr.Blocks(
            theme=gr.themes.Soft(primary_hue="slate"),
            js=JS_LIGHT_THEME,
            css=CSS,
        ) as demo:
            gr.Markdown(
                """
                <header class="app-header">
                    <div class="brand-mark">R</div>
                    <div>
                        <h1>Local Assistant</h1>
                        <p>Private and on-device</p>
                    </div>
                    <span class="status-pill"><i></i> Local &amp; private</span>
                </header>
                """
            )
            initial_history = self._active_history["messages"]
            current_history = gr.State(self._active_history["id"])
            with gr.Tab("Chat"):
                history_sidebar_state = gr.State(True)
                history_sidebar_toggle = gr.Button(
                    "☰  History", elem_classes=["history-sidebar-toggle"]
                )
                with gr.Row(
                    variant=self._variant,
                    equal_height=False,
                    elem_classes=["app-shell"],
                ):
                    with gr.Column(
                        scale=10,
                        variant=self._variant,
                        elem_classes=["conversation-sidebar"],
                    ) as history_sidebar:
                        history_selector = gr.Dropdown(
                            label="Conversations",
                            choices=self._history_choices(),
                            value=None,
                            interactive=True,
                            show_label=False,
                            elem_id="history-selector",
                        )
                        history_search = gr.Textbox(
                            placeholder="Search conversations...",
                            show_label=False,
                            elem_id="history-search",
                        )
                        new_chat_btn = gr.Button(
                            "＋  New chat",
                            elem_id="new-chat-button",
                            elem_classes=["primary-action"],
                        )
                        rename_input = gr.Textbox(
                            label="New chat name",
                            placeholder="Rename conversation",
                            show_label=False,
                        )
                        with gr.Row():
                            rename_chat_btn = gr.Button(
                                "Rename", elem_classes=["secondary-action"]
                            )
                            delete_chat_btn = gr.Button(
                                "Delete", elem_classes=["danger-action"]
                            )
                    with gr.Column(
                        scale=30,
                        variant=self._variant,
                        elem_classes=["conversation-main"],
                    ):
                        history_chatbot = gr.Chatbot(
                            elem_id="history-chatbot",
                            layout="bubble",
                            value=initial_history,
                            height=550,
                            show_label=False,
                            container=False,
                            show_copy_button=True,
                            bubble_full_width=False,
                            avatar_images=self._avatar_images,
                            placeholder="<h2>How can I help you?</h2>",
                        )
                        with gr.Row(
                            variant=self._variant,
                            elem_classes=["message-composer"],
                        ):
                            history_chat_mode = gr.Dropdown(
                                choices=["chat", "QA"],
                                value="QA",
                                show_label=False,
                                interactive=True,
                                visible=False,
                            )
                            gr.HTML(
                                """
                                <button id="voice-launcher" type="button"
                                    aria-label="Open voice mode">🎙</button>
                                """,
                                elem_id="voice-launcher-container",
                            )
                            history_message = gr.MultimodalTextbox(
                                elem_id="history-message-input",
                                value=DefaultElement.DEFAULT_MESSAGE,
                                placeholder="Message your local assistant...",
                                file_types=CHAT_FILE_TYPES,
                                show_label=False,
                                scale=6,
                                lines=1,
                            )
                        history_status = gr.Markdown(
                            "Ready",
                            elem_id="chat-status",
                        )
                        voice_input = gr.Textbox(
                            show_label=False,
                            elem_id="voice-input",
                            visible=False,
                        )
                        voice_status = gr.Textbox(
                            value="Ready",
                            show_label=False,
                            elem_id="voice-status",
                            visible=False,
                        )
                        voice_audio_state = gr.State(0)
                        voice_panel = gr.HTML(elem_id="voice-panel")
            with gr.Tab("Workspace", visible=False):
                sidebar_state = gr.State(True)
                with gr.Row(variant=self._variant, equal_height=False):
                    with gr.Column(
                        variant=self._variant, scale=10, visible=sidebar_state.value
                    ) as setting:
                        with gr.Column():
                            status = gr.Textbox(
                                label="Assistant status",
                                value="Ready!",
                                interactive=False,
                            )
                            model = gr.Dropdown(
                                label="Model",
                                choices=[
                                    "llama3.2:3b",
                                    "qwen2.5-coder:7b",
                                ],
                                value=self._pipeline.get_model_name(),
                                interactive=True,
                                allow_custom_value=True,
                            )
                            with gr.Row():
                                pull_btn = gr.Button(
                                    value="Pull Model", visible=False, min_width=50
                                )
                                cancel_btn = gr.Button(
                                    value="Cancel", visible=False, min_width=50
                                )

                            documents = gr.Files(
                                label="Knowledge files",
                                value=[],
                                file_types=sorted(DOCUMENT_SUFFIXES),
                                file_count="multiple",
                                height=150,
                                interactive=True,
                            )
                            with gr.Row():
                                upload_doc_btn = gr.UploadButton(
                                    label="Upload",
                                    value=[],
                                    file_types=[
                                        ".txt",
                                        ".pdf",
                                        ".csv",
                                        ".md",
                                        ".json",
                                        ".docx",
                                        ".xlsx",
                                    ],
                                    file_count="multiple",
                                    min_width=20,
                                    visible=False,
                                )
                                reset_doc_btn = gr.Button(
                                    "Reset", min_width=20, visible=False
                                )

                    with gr.Column(scale=30, variant=self._variant):
                        chatbot = gr.Chatbot(
                            elem_id="chatbot-main",
                            layout="bubble",
                            value=[],
                            height=550,
                            scale=2,
                            show_copy_button=True,
                            bubble_full_width=False,
                            avatar_images=self._avatar_images,
                        )

                        with gr.Row(variant=self._variant):
                            chat_mode = gr.Dropdown(
                                choices=["chat", "QA"],
                                value="QA",
                                min_width=50,
                                show_label=False,
                                interactive=True,
                                allow_custom_value=False,
                            )
                            message = gr.MultimodalTextbox(
                                elem_id="message-input",
                                value=DefaultElement.DEFAULT_MESSAGE,
                                placeholder="Enter you message:",
                                file_types=CHAT_FILE_TYPES,
                                show_label=False,
                                scale=6,
                                lines=1,
                            )
                        with gr.Row(variant=self._variant):
                            ui_btn = gr.Button(
                                value="Hide workspace"
                                if sidebar_state.value
                                else "Show workspace",
                                min_width=20,
                            )
                            undo_btn = gr.Button(value="Undo", min_width=20)
                            clear_btn = gr.Button(value="Clear chat", min_width=20)
                            reset_btn = gr.Button(value="Reset", min_width=20)

            with gr.Tab("Settings", visible=False):
                with gr.Row(variant=self._variant, equal_height=False):
                    with gr.Column():
                        system_prompt = gr.Textbox(
                            label="System Prompt",
                            value=self._pipeline.get_system_prompt(),
                            interactive=True,
                            lines=10,
                            max_lines=50,
                        )
                        sys_prompt_btn = gr.Button(value="Set System Prompt")

            with gr.Tab("Diagnostics", visible=False):
                with gr.Row(variant=self._variant):
                    log = gr.Code(
                        label="", language="markdown", interactive=False, lines=30
                    )
                    demo.load(
                        self._logger.read_logs,
                        outputs=[log],
                        every=1,
                        show_progress="hidden",
                        # scroll_to_output=True,
                    )

            clear_btn.click(self._clear_chat, outputs=[message, chatbot, status])
            cancel_btn.click(
                lambda: (gr.update(visible=False), gr.update(visible=False), None),
                outputs=[pull_btn, cancel_btn, model],
            )
            undo_btn.click(self._undo_chat, inputs=[chatbot], outputs=[chatbot])
            reset_btn.click(
                self._reset_chat, outputs=[message, chatbot, documents, status]
            )
            pull_btn.click(
                lambda: (gr.update(visible=False), gr.update(visible=False)),
                outputs=[pull_btn, cancel_btn],
            ).then(
                self._pull_model,
                inputs=[model],
                outputs=[message, chatbot, status, model],
            ).then(self._change_model, inputs=[model], outputs=[status])
            message.submit(
                self._get_respone,
                inputs=[chat_mode, message, chatbot, current_history],
                outputs=[message, chatbot, status],
            ).then(
                self._save_chat_history,
                inputs=[current_history, chatbot],
                outputs=[history_selector, current_history],
            )
            model.change(
                self._get_confirm_pull_model,
                inputs=[model],
                outputs=[pull_btn, cancel_btn, status],
            )
            documents.change(
                self._processing_document,
                inputs=[documents],
                outputs=[system_prompt, status],
            ).then(
                self._show_document_btn,
                inputs=[documents],
                outputs=[upload_doc_btn, reset_doc_btn],
            )

            sys_prompt_btn.click(self._change_system_prompt, inputs=[system_prompt])
            ui_btn.click(
                self._show_hide_setting,
                inputs=[sidebar_state],
                outputs=[ui_btn, setting, sidebar_state],
            )
            upload_doc_btn.upload(
                self._upload_document,
                inputs=[documents, upload_doc_btn],
                outputs=[documents, upload_doc_btn],
            )
            reset_doc_btn.click(
                self._reset_document, outputs=[documents, upload_doc_btn, reset_doc_btn]
            )
            demo.load(self._welcome, outputs=[message, chatbot, status])
            new_chat_btn.click(
                self._start_new_chat,
                outputs=[
                    history_message,
                    history_chatbot,
                    history_selector,
                    current_history,
                ],
            )
            history_sidebar_toggle.click(
                self._toggle_history_sidebar,
                inputs=[history_sidebar_state],
                outputs=[
                    history_sidebar_toggle,
                    history_sidebar,
                    history_sidebar_state,
                ],
            )
            history_selector.change(
                self._open_chat,
                inputs=[history_selector],
                outputs=[
                    history_message,
                    history_chatbot,
                    current_history,
                ],
            )
            history_search.input(
                lambda query: gr.update(choices=self._search_histories(query)),
                inputs=[history_search],
                outputs=[history_selector],
            )
            rename_chat_btn.click(
                self._rename_chat,
                inputs=[history_selector, rename_input],
                outputs=[history_selector, rename_input],
            )
            delete_chat_btn.click(
                self._delete_chat,
                inputs=[history_selector],
                outputs=[
                    history_message,
                    history_chatbot,
                    history_selector,
                    current_history,
                ],
            )
            history_message.submit(
                self._get_history_response,
                inputs=[
                    history_chat_mode,
                    history_message,
                    history_chatbot,
                    current_history,
                ],
                outputs=[history_message, history_chatbot, history_status],
            ).then(
                self._save_chat_history,
                inputs=[current_history, history_chatbot],
                outputs=[history_selector, current_history],
            )
            voice_input.input(
                self._transcribe_audio,
                inputs=[voice_input, voice_audio_state],
                outputs=[
                    history_message,
                    voice_status,
                    voice_panel,
                    voice_audio_state,
                ],
            )
            demo.load(
                self._initialize_history_view,
                outputs=[
                    history_message,
                    history_chatbot,
                    history_selector,
                    current_history,
                ],
            )

        return demo
