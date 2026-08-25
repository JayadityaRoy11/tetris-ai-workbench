import docker
from docker.errors import ContainerError, ImageNotFound, APIError


IMAGE_NAME = "team-tetris-sandbox"
DEFAULT_TIMEOUT = 10


def run_code(
    code: str,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """
    Execute Python code inside an isolated Docker container.

    Returns:
        {
            "success": bool,
            "stdout": str,
            "stderr": str,
            "exit_code": int,
            "timed_out": bool
        }
    """

    client = docker.from_env()
    container = None

    try:
        container = client.containers.run(
            image=IMAGE_NAME,
            command=["python", "-c", code],
            detach=True,
            network_disabled=True,
            mem_limit="512m",
            nano_cpus=1_000_000_000,
            pids_limit=64,
            cap_drop=["ALL"],
            security_opt=["no-new-privileges:true"],
        )

        try:
            result = container.wait(timeout=timeout)
        except Exception:
            # Timeout or Docker API interruption.
            try:
                container.kill()
            except Exception:
                pass

            return {
                "success": False,
                "stdout": "",
                "stderr": f"Execution timed out after {timeout} seconds.",
                "exit_code": -1,
                "timed_out": True,
            }

        stdout = container.logs(
            stdout=True,
            stderr=False
        ).decode("utf-8", errors="replace")

        stderr = container.logs(
            stdout=False,
            stderr=True
        ).decode("utf-8", errors="replace")

        exit_code = result.get("StatusCode", -1)

        return {
            "success": exit_code == 0,
            "stdout": stdout,
            "stderr": stderr,
            "exit_code": exit_code,
            "timed_out": False,
        }

    except ImageNotFound:
        return {
            "success": False,
            "stdout": "",
            "stderr": (
                f"Docker image '{IMAGE_NAME}' was not found. "
                "Build it first with: "
                f"docker build -t {IMAGE_NAME} ./sandbox"
            ),
            "exit_code": -1,
            "timed_out": False,
        }

    except APIError as e:
        return {
            "success": False,
            "stdout": "",
            "stderr": f"Docker API error: {e}",
            "exit_code": -1,
            "timed_out": False,
        }

    finally:
        if container is not None:
            try:
                container.remove(force=True)
            except Exception:
                pass

        client.close()