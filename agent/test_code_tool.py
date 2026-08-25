from agent.tools import execute_python


if __name__ == "__main__":

    code = """
numbers = [0, 1]

for _ in range(8):
    numbers.append(numbers[-1] + numbers[-2])

print(numbers)
"""

    result = execute_python.invoke({
        "code": code
    })

    print("=" * 60)
    print("CODE EXECUTION TOOL TEST")
    print("=" * 60)
    print(result)