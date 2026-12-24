"""GenPlanner's logging leaves the sinks and messages of the application alone."""

import io

import pytest
from loguru import logger

import genplanner
from genplanner import config


@pytest.fixture
def restore_logging():
    # Requested before capfd, so the sinks are rebuilt on the stderr that later tests write to.
    yield
    config.change_logger_lvl("INFO")


def _emit(package, message):
    logger.patch(lambda record: record.update(name=package)).info(message)


def test_changing_level_keeps_application_sink(restore_logging):
    stream = io.StringIO()
    sink = logger.add(stream, format="{message}")
    try:
        config.change_logger_lvl("ERROR")
        _emit("application", "still here")
    finally:
        logger.remove(sink)
    assert stream.getvalue() == "still here\n"


def test_each_message_is_printed_once_at_its_own_level(restore_logging, capfd):
    config.change_logger_lvl("WARNING")
    config.change_logger_lvl("ERROR")
    _emit("genplanner.tasks", "planner info")
    _emit("application", "application info")
    err = capfd.readouterr().err
    assert "planner info" not in err
    assert err.count("application info") == 1


def test_unknown_level_keeps_current_sinks(restore_logging, capfd):
    config.change_logger_lvl("INFO")
    with pytest.raises(ValueError):
        config.change_logger_lvl("LOUD")
    _emit("genplanner.tasks", "planner info")
    assert capfd.readouterr().err.count("planner info") == 1


def test_config_is_public():
    assert genplanner.config is config
