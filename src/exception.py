import sys
import traceback
from types import ModuleType


def error_message_detail(error: BaseException, error_detail: ModuleType = sys) -> str:
    _, _, exc_traceback = error_detail.exc_info()
    if exc_traceback is None:
        return f"{type(error).__name__}: {error}"

    frame = traceback.extract_tb(exc_traceback)[-1]
    return (
        f"Error in {frame.filename}, line {frame.lineno}, "
        f"in {frame.name}: {error}"
    )


class CustomException(Exception):
    def __init__(
        self, error_message: BaseException | str, error_detail: ModuleType = sys
    ) -> None:
        self.error_message = error_message_detail(error_message, error_detail)
        super().__init__(self.error_message)

    def __str__(self) -> str:
        return self.error_message
