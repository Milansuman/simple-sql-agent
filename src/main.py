from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain.messages import AnyMessage
from langchain.tools import tool
from dotenv import load_dotenv
import os
from netra import Netra
from netra.decorators import task

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
NETRA_API_KEY = os.getenv("NETRA_API_KEY")

llm = ChatGroq(api_key=GROQ_API_KEY, model="openai/gpt-oss-120b")

Netra.init(
    headers=f"x-api-key={NETRA_API_KEY}",
    app_name="sql-agent-python",
)

@tool
@task
def get_schema_info(table_name: str) -> str:
    """Get the schema information for database tables. Pass 'all' to see all tables, or pass a specific table name (users, orders, products).
    
    Args:
        table_name: The name of the table to get schema for, or 'all' for all tables
    """
    # Example schema - in a real app, this would query actual database
    schemas = {
        "users": "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, email TEXT, created_at TIMESTAMP)",
        "orders": "CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER, product TEXT, amount DECIMAL, order_date TIMESTAMP)",
        "products": "CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, price DECIMAL, category TEXT, stock INTEGER)"
    }
    
    if table_name == "all":
        return f"Available tables: {', '.join(schemas.keys())}\n\n{chr(10).join(schemas.values())}"
    
    return schemas.get(table_name, f"Table not found. Available tables: {', '.join(schemas.keys())}")


agent = create_agent(
    model=llm,
    tools=[get_schema_info],
    system_prompt="""You are a SQL query generation assistant. Your job is to:
1. First check the database schema using the get_schema_info tool
2. Generate syntactically correct SQL queries based on user questions
3. Always use proper SQL syntax (SELECT, FROM, WHERE, JOIN, etc.)
4. Return only the SQL query in your final answer
5. Add comments in the SQL to explain complex parts

When generating queries:
- Use appropriate JOINs when querying multiple tables
- Add WHERE clauses for filtering
- Use ORDER BY and LIMIT when relevant
- Always validate table and column names against the schema

Provide the final SQL query in a code block."""
)

def main():
    print("SQL Agent initialized. Ask me to generate SQL queries!")
    print("Type 'exit' to quit.\n")
    
    messages = []
    
    while True:
        try:
            question = input("You: ")
            
            if question.lower() == "exit":
                print("Goodbye!")
                break
            
            if not question.strip():
                continue
            
            messages.append({"role": "user", "content": question})
            
            result = agent.invoke({"messages": messages})
            
            last_message = result["messages"][-1]
            print(f"\nAgent: {last_message.content}\n")
            
            messages = result["messages"]
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}\n")

if __name__ == "__main__":
    main()
