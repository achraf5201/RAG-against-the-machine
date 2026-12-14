import json


class Tools:
    @staticmethod
    def _load_metadata(path) -> None:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def print_and_exit(e: BaseException) -> None:
        """Print an error and terminate the process.

        Args:
            e: The exception to print.

        Raises:
            SystemExit: Always.
        """
        print(e)
        exit()
