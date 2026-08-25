from sandbox.runner import run_code


if __name__ == "__main__":
    code = """
import urllib.request

urllib.request.urlopen("https://example.com", timeout=3)
"""

    result = run_code(code)

    print("=" * 60)
    print("SANDBOX TEST")
    print("=" * 60)

    print("Success:", result["success"])
    print("Exit code:", result["exit_code"])
    print("Timed out:", result["timed_out"])

    print("\nSTDOUT:")
    print(result["stdout"])

    print("\nSTDERR:")
    print(result["stderr"])