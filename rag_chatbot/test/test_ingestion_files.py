import io

import httpx
import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from docx import Document

from rag_chatbot.core.ingestion import LocalDataIngestion
from rag_chatbot.core.engine import retriever as retriever_module
from rag_chatbot.core.engine.retriever import LocalRetriever
from rag_chatbot import speech as speech_module
from rag_chatbot.speech import LocalSpeechRecognizer
from rag_chatbot.ui.ui import DefaultElement, LocalChatbotUI, MAX_FILE_SIZE


def test_docx_attachment_is_ingested_and_summarized(tmp_path):
    attachment = tmp_path / "report.docx"
    document = Document()
    document.add_paragraph("The report describes document retrieval and summarization.")
    document.save(attachment)
    assert "document retrieval" in LocalDataIngestion()._extract_text(str(attachment))
    events = []

    class Pipeline:
        ingested_files = None

        def store_nodes(self, input_files):
            self.ingested_files = input_files
            events.append("ingested")

        def set_chat_mode(self):
            pass

        def set_auto_mode(self, message):
            pass

        def get_model_name(self):
            return "llama3.2:3b"

        def query(self, chat_mode, message, chatbot):
            return object()

    class LLMResponse:
        def stream_response(self, message, history, response):
            yield (
                DefaultElement.DEFAULT_MESSAGE,
                history + [[message, "Summary"]],
                "Completed!",
            )

    class SpeechRecognizer:
        def release(self):
            events.append("released")

    ui = LocalChatbotUI.__new__(LocalChatbotUI)
    ui._pipeline = Pipeline()
    ui._logger = io.StringIO()
    ui._llm_response = LLMResponse()
    ui._speech_recognizer = SpeechRecognizer()

    results = list(
        ui._get_respone(
            "QA",
            {"text": "Summarize this document", "files": [{"path": str(attachment)}]},
            [],
            None,
        )
    )

    assert ui._pipeline.ingested_files == [str(attachment)]
    assert events == ["released", "ingested"]
    assert results[-1][1][-1][1] == "Summary"


def test_speech_recognizer_release_clears_pipeline():
    recognizer = LocalSpeechRecognizer()
    recognizer._pipeline = object()

    recognizer.release()

    assert recognizer._pipeline is None


def test_model_http_error_is_shown_in_chat():
    request = httpx.Request("POST", "http://localhost:11434/api/chat")
    response = httpx.Response(
        500, request=request, text='{"error":"GPU out of memory"}'
    )
    error = httpx.HTTPStatusError(
        "Ollama request failed", request=request, response=response
    )

    class Pipeline:
        def get_model_name(self):
            return "llama3.2:3b"

        def set_auto_mode(self, message):
            pass

        def query(self, chat_mode, message, chatbot):
            raise error

    ui = LocalChatbotUI.__new__(LocalChatbotUI)
    ui._pipeline = Pipeline()
    ui._logger = io.StringIO()
    ui._llm_response = object()

    results = list(ui._get_respone("QA", {"text": "Question"}, [], None))

    assert results[-1][2] == "Model request failed"
    assert "GPU out of memory" in results[-1][1][-1][1]


def test_audio_transcription_request_returns_transcript(tmp_path):
    attachment = tmp_path / "sample.wav"
    attachment.write_bytes(b"wav")

    class SpeechRecognizer:
        def transcribe(self, audio_path):
            return "The recorded words are returned directly."

    ui = LocalChatbotUI.__new__(LocalChatbotUI)
    ui._pipeline = object()
    ui._speech_recognizer = SpeechRecognizer()
    ui._logger = io.StringIO()
    ui._llm_response = object()

    results = list(
        ui._get_respone(
            "QA",
            {
                "text": "Transcip the attached audio",
                "files": [{"path": str(attachment)}],
            },
            [],
            None,
        )
    )

    assert results[-1][2] == DefaultElement.COMPLETED_STATUS
    assert "The recorded words are returned directly." in results[-1][1][-1][1]


def test_audio_video_decoder_fallback_returns_mono_16khz(tmp_path, monkeypatch):
    attachment = tmp_path / "sample.wav"
    sf.write(attachment, np.zeros(2205, dtype=np.float32), 22050)

    def unsupported_by_soundfile(*args, **kwargs):
        raise RuntimeError("force PyAV fallback")

    monkeypatch.setattr(speech_module.sf, "read", unsupported_by_soundfile)
    sample_rate, audio = LocalSpeechRecognizer._read_audio_file(attachment)

    assert sample_rate == 16000
    assert audio.ndim == 1
    assert audio.size == 1600


def test_large_document_sets_use_bounded_vector_retrieval(monkeypatch):
    captured = {}

    class FakeVectorIndexRetriever:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    class FakeSettings:
        embed_model = object()

    monkeypatch.setattr(
        retriever_module, "VectorStoreIndex", lambda nodes: object()
    )
    monkeypatch.setattr(retriever_module, "VectorIndexRetriever", FakeVectorIndexRetriever)
    monkeypatch.setattr(retriever_module, "Settings", FakeSettings)

    retriever = LocalRetriever()
    result = retriever.get_retrievers(
        [object()] * 20, llm=object(), use_router=False
    )

    assert isinstance(result, FakeVectorIndexRetriever)
    assert captured["similarity_top_k"] == 6


def test_extracts_xlsx_sheets(tmp_path):
    workbook = tmp_path / "report.xlsx"
    with pd.ExcelWriter(workbook) as writer:
        pd.DataFrame({"name": ["Ada"], "score": [98]}).to_excel(
            writer, sheet_name="Results", index=False
        )

    text = LocalDataIngestion()._extract_text(str(workbook))

    assert "Sheet: Results" in text
    assert "Ada,98" in text
    ui = LocalChatbotUI.__new__(LocalChatbotUI)
    assert ui._validate_message_files({"files": [str(workbook)]}) == [str(workbook)]


def test_extracts_and_accepts_txt_attachment(tmp_path):
    attachment = tmp_path / "notes.txt"
    attachment.write_text("Software engineering uses a systematic process.", encoding="utf-8")

    text = LocalDataIngestion()._extract_text(str(attachment))
    ui = LocalChatbotUI.__new__(LocalChatbotUI)

    assert "systematic process" in text
    assert ui._validate_message_files({"files": [str(attachment)]}) == [
        str(attachment)
    ]


def test_extracts_source_code(tmp_path):
    source = tmp_path / "example.py"
    source.write_text("def answer():\n    return 42\n", encoding="utf-8")

    assert "return 42" in LocalDataIngestion()._extract_text(str(source))


def test_rejects_unsupported_attachment(tmp_path):
    attachment = tmp_path / "archive.zip"
    attachment.write_bytes(b"archive")
    ui = LocalChatbotUI.__new__(LocalChatbotUI)

    with pytest.raises(ValueError, match="not supported"):
        ui._validate_message_files({"files": [str(attachment)]})


def test_rejects_oversized_attachment(tmp_path):
    attachment = tmp_path / "large.pdf"
    with attachment.open("wb") as file:
        file.seek(MAX_FILE_SIZE)
        file.write(b"\0")
    ui = LocalChatbotUI.__new__(LocalChatbotUI)

    with pytest.raises(ValueError, match="25 MB"):
        ui._validate_message_files({"files": [str(attachment)]})
