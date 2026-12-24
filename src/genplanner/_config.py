import os
import sys
from typing import Literal

from loguru import logger

_LOGURU_DEFAULT_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
)


def _is_genplanner(record) -> bool:
    name = record["name"] or ""
    return name == "genplanner" or name.startswith("genplanner.")


def _not_genplanner(record) -> bool:
    return not _is_genplanner(record)


def _loguru_has_only_default_sink() -> bool:
    handlers = getattr(getattr(logger, "_core", None), "handlers", None)
    return handlers is not None and set(handlers) == {0}


class Config:

    def __init__(self):
        self.logger = logger
        self.roads_width_def = {"high speed highway": 20, "regulated highway": 10, "local road": 5}
        self.point_pool_seed = 42
        self.point_pool_size = 200
        self.minimum_block_area = 20_000
        self._log_handlers: list[int] = []
        self._other_sink: int | None = None
        # An application that set up loguru before importing GenPlanner keeps its sinks as they are.
        if _loguru_has_only_default_sink():
            self.change_logger_lvl("INFO")

    def change_logger_lvl(self, lvl: Literal["TRACE", "DEBUG", "INFO", "WARNING", "ERROR"]):
        """
        Write GenPlanner messages of ``lvl`` and above to standard error.

        Only GenPlanner's own sink and the default sink of loguru are replaced; sinks added by the application stay.
        Messages of other packages keep the default sink's level and format. A sink that the application adds
        without a filter also prints GenPlanner messages; ``logger.disable("genplanner")`` silences them everywhere.
        """
        lvl = "WARNING" if lvl == "WARN" else lvl
        threshold = self.logger.level(lvl).no  # an unknown level fails before any sink is removed
        replaced_default = False
        for handler_id in (*self._log_handlers, 0):
            try:
                self.logger.remove(handler_id)
            except ValueError:  # already removed by the application
                continue
            replaced_default |= handler_id in (0, self._other_sink)
        self._other_sink = None
        self._log_handlers = [self.logger.add(sys.stderr, level=threshold, filter=_is_genplanner)]
        if replaced_default:
            self._other_sink = self.logger.add(
                sys.stderr,
                level=os.getenv("LOGURU_LEVEL", "DEBUG"),
                filter=_not_genplanner,
                format=os.getenv("LOGURU_FORMAT", _LOGURU_DEFAULT_FORMAT),
            )
            self._log_handlers.append(self._other_sink)


config = Config()
