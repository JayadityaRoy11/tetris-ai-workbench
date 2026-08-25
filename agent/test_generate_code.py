from agent.tools import generate_code


def main():

    print("=" * 60)
    print("QWEN-CODER GENERATE CODE TEST")
    print("=" * 60)

    request = """
Write a Python function that calculates the first
10 Fibonacci numbers.
"""

    result = generate_code.invoke(request)

    print("\nGENERATED CODE:")
    print(result)


if __name__ == "__main__":
    main()