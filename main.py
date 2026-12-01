
import ast
import operator
import ollama

# ==========================================
# DAY 1: LOCAL AI PERSONAL ASSISTANT
# ==========================================

MODEL = "qwen3:4b-instruct"

SYSTEM_PROMPT = """
You are a helpful personal AI assistant.

Your responsibilities:
1. Answer questions clearly.
2. Explain difficult concepts simply.
3. Help with programming and research.
4. Use the calculator tool for arithmetic.
5. Remember relevant details from this conversation.
6. Never pretend you used a tool when you did not.
"""

messages = [
    {
        "role": "system",
        "content": SYSTEM_PROMPT
    }
]

# ==========================================
# SAFE CALCULATOR
# ==========================================

OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def calculate(expression):
    """Safely calculate basic arithmetic."""

    if len(expression) > 100:
        return "Error: Expression too long."

    try:
        tree = ast.parse(expression, mode="eval")

        def evaluate(node):

            if isinstance(node, ast.Expression):
                return evaluate(node.body)

            if isinstance(node, ast.Constant):
                if type(node.value) in (int, float):
                    return node.value
                raise ValueError("Only numbers allowed.")

            if isinstance(node, ast.BinOp):

                op_type = type(node.op)

                if op_type not in OPERATORS:
                    raise ValueError("Unsupported operation.")

                left = evaluate(node.left)
                right = evaluate(node.right)

                if op_type == ast.Pow and abs(right) > 10:
                    raise ValueError("Exponent too large.")

                return OPERATORS[op_type](left, right)

            if isinstance(node, ast.UnaryOp):

                op_type = type(node.op)

                if op_type not in OPERATORS:
                    raise ValueError("Unsupported operation.")

                return OPERATORS[op_type](evaluate(node.operand))

            raise ValueError("Invalid expression.")

        result = evaluate(tree)

        if isinstance(result, (int, float)) and abs(result) > 1e100:
            return "Error: Result too large."

        return result

    except ZeroDivisionError:
        return "Error: Division by zero."

    except Exception as error:
        return f"Calculation error: {error}"


# ==========================================
# AGENT TOOL DEFINITIONS
# ==========================================

tools = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "Calculate mathematical expressions. "
                "Use this tool for arithmetic questions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Mathematical expression"
                    }
                },
                "required": ["expression"]
            }
        }
    }
]

available_functions = {
    "calculate": calculate
}


# ==========================================
# AI AGENT EXECUTION
# ==========================================

def run_agent(user_input):

    messages.append({
        "role": "user",
        "content": user_input
    })

    for attempt in range(3):

        response = ollama.chat(
            model=MODEL,
            messages=messages,
            tools=tools
        )

        message = response.message

        # If no tool is requested, return the answer
        if not message.tool_calls:
            messages.append(message)
            return message.content

        # Store the assistant's tool request
        messages.append(message)

        # Execute requested tools
        for tool_call in message.tool_calls:

            function_name = tool_call.function.name
            arguments = tool_call.function.arguments

            print(
                f"\n[Agent is using tool: {function_name}]"
            )

            function = available_functions.get(function_name)

            if function is None:
                result = "Error: Tool not found."

            else:
                try:
                    result = function(**arguments)

                except Exception as error:
                    result = f"Tool error: {error}"

            print(f"[Tool result: {result}]")

            # Return tool result to the AI model
            messages.append({
                "role": "tool",
                "tool_name": function_name,
                "content": str(result)
            })

    return "Agent reached its tool-call limit."


# ==========================================
# MAIN CHAT INTERFACE
# ==========================================

def main():

    print("=" * 50)
    print("       LOCAL AI PERSONAL ASSISTANT")
    print("=" * 50)

    print(f"Model: {MODEL}")
    print("Memory: Active for this session")
    print("Tools: Calculator")

    print("\nType 'exit' to quit.")
    print("Type 'clear' to reset conversation.")

    while True:

        user_input = input("\nYou: ").strip()

        if not user_input:
            continue

        if user_input.lower() == "exit":
            print("\nAssistant: Goodbye!")
            break

        if user_input.lower() == "clear":

            messages.clear()

            messages.append({
                "role": "system",
                "content": SYSTEM_PROMPT
            })

            print("\nAssistant: Conversation reset.")
            continue

        try:

            answer = run_agent(user_input)

            print(f"\nAssistant: {answer}")

        except Exception as error:

            print(f"\nError: {error}")

            print(
                "Check that Ollama is running "
                "and your model is installed."
            )


# ==========================================
# START APPLICATION
# ==========================================

if __name__ == "__main__":
    main()
