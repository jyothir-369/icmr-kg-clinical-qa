import uuid
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel

from src.config import settings
from src.llm import complete_json, complete_text


class SampleModel(BaseModel):
    message: str
    count: int


def test_llm_model_unset_raises():
    orig_model = settings.llm_model
    try:
        settings.llm_model = ""
        with pytest.raises(ValueError, match="LLM_MODEL"):
            complete_text("system", "user")
    finally:
        settings.llm_model = orig_model


def test_complete_text_mocked(tmp_path):
    orig_model = settings.llm_model
    orig_data_dir = settings.data_dir
    try:
        settings.llm_model = "test-model"
        settings.data_dir = tmp_path
        unique_user = f"user prompt {uuid.uuid4()}"
        mock_response = MagicMock()
        mock_block = MagicMock()
        mock_block.type = "text"
        mock_block.text = "Hello world"
        mock_response.content = [mock_block]

        with patch("anthropic.Anthropic") as mock_client_cls:
            mock_client = mock_client_cls.return_value
            mock_client.messages.create.return_value = mock_response

            res = complete_text("system prompt", unique_user)
            assert res == "Hello world"
            mock_client.messages.create.assert_called_once()
    finally:
        settings.llm_model = orig_model
        settings.data_dir = orig_data_dir


def test_complete_json_mocked(tmp_path):
    orig_model = settings.llm_model
    orig_data_dir = settings.data_dir
    try:
        settings.llm_model = "test-model"
        settings.data_dir = tmp_path
        unique_user = f"user json {uuid.uuid4()}"
        mock_response = MagicMock()
        mock_block = MagicMock()
        mock_block.type = "text"
        mock_block.text = '{"message": "success", "count": 42}'
        mock_response.content = [mock_block]

        with patch("anthropic.Anthropic") as mock_client_cls:
            mock_client = mock_client_cls.return_value
            mock_client.messages.create.return_value = mock_response

            res = complete_json("system prompt", unique_user, SampleModel)
            assert res == {"message": "success", "count": 42}
    finally:
        settings.llm_model = orig_model
        settings.data_dir = orig_data_dir
