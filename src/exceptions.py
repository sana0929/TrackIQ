"""Application-specific errors with readable messages."""


class TraceIQError(Exception):
    """Base error for the investigation pipeline."""


class MissingIndexError(TraceIQError):
    pass


class EmptyInputError(TraceIQError):
    pass


class LLMConfigError(TraceIQError):
    pass


class LLMResponseError(TraceIQError):
    pass


class DatabaseUnavailableError(TraceIQError):
    pass
