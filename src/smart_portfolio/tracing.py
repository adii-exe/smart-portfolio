
import time
import logging

logger = logging.getLogger(__name__)


def trace_node(node_name, node_function):

    def wrapper(state):

        start_time = time.perf_counter()

        logger.info(
            "[NODE START] %s",
            node_name
        )

        try:
            result = node_function(state)

            duration = time.perf_counter() - start_time

            logger.info(
                "[NODE END] %s | duration=%.3fs | updated_fields=%s",
                node_name,
                duration,
                list(result.keys())
            )

            return result

        except Exception:
            duration = time.perf_counter() - start_time

            logger.exception(
                "[NODE ERROR] %s | duration=%.3fs",
                node_name,
                duration
            )

            raise

    return wrapper
