"""A database URL with an unquoted @ in the password is refused clearly, without echoing it."""

from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from telltale_api.db import DatabaseUrlError, check_database_url
from telltale_api.main import StartupError, create_app

SECRET = "pa@ss7398"


@pytest.mark.parametrize(
    "url",
    [
        "sqlite://",
        "sqlite:///./dev.db",
        "postgresql+psycopg://telltale:abc123@db:5432/telltale",
        "postgresql+psycopg://telltale:abc123@127.0.0.1:5432/telltale",
        "postgresql+psycopg://telltale:abc123@[::1]:5432/telltale",
        "postgresql+psycopg://telltale:pa%40ss@db.example-1.com:5432/telltale",
    ],
)
def test_good_urls_pass(url):
    check_database_url(url)


@pytest.mark.parametrize(
    "url",
    [
        f"postgresql+psycopg://telltale:{SECRET}@db:5432/telltale",
        "postgresql+psycopg://telltale:abc@db:5432/telltale".replace("db", "d b"),
        "postgresql+psycopg://telltale:abc@:5432/telltale",
    ],
)
def test_a_bad_host_is_refused_and_nothing_from_the_url_is_quoted(url):
    with pytest.raises(DatabaseUrlError) as error:
        check_database_url(url)
    text = str(error.value)
    assert "valid host name" in text and "percent-encode" in text
    assert "pa@ss" not in text and "7398" not in text and "telltale" not in text


def test_an_unparsable_url_is_refused_without_quoting_it():
    with pytest.raises(DatabaseUrlError, match="cannot be parsed") as error:
        check_database_url("not a url at all")
    assert "not a url" not in str(error.value)


def test_the_service_refuses_to_start_and_does_not_echo_the_password(world):
    url = f"postgresql+psycopg://telltale:{SECRET}@db:5432/telltale"
    with pytest.raises(StartupError) as error:
        with TestClient(create_app(replace(world.settings, database_url=url))):
            pass
    text = str(error.value)
    assert "TELLTALE_DATABASE_URL" in text and "valid host name" in text
    assert "7398" not in text and "pa@ss" not in text and "db:5432" not in text
    assert error.value.__cause__ is None and error.value.__suppress_context__
