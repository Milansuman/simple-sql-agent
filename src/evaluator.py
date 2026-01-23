from langchain.agents import create_agent
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
from netra import Netra
from netra.evaluation import (
    BaseEvaluator,
    DatasetItem,
    EvaluatorConfig,
    EvaluatorContext,
    EvaluatorOutput,
    LocalDataset,
    ScoreType,
)
from main import get_schema_info
import re
from typing import Any

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
NETRA_API_KEY = os.getenv("NETRA_API_KEY")

# Initialize Netra
Netra.init(
    headers=f"x-api-key={NETRA_API_KEY}",
    app_name="sql-agent-evaluator",
)


def extract_sql_query(text: str) -> str:
    """Extract SQL query from agent response"""
    # Try to find SQL in code blocks
    code_block_match = re.search(r'```sql\n(.*?)\n```', text, re.DOTALL | re.IGNORECASE)
    if code_block_match:
        return code_block_match.group(1).strip()
    
    code_block_match = re.search(r'```\n(.*?)\n```', text, re.DOTALL)
    if code_block_match:
        return code_block_match.group(1).strip()
    
    # Try to find SELECT statements
    select_match = re.search(r'(SELECT\s+.*?;?)\s*$', text, re.DOTALL | re.IGNORECASE)
    if select_match:
        return select_match.group(1).strip()
    
    return text.strip()


def generate_sql_query(question: str) -> str:
    """
    Task function that generates SQL query from natural language question
    
    Args:
        question: Natural language question
        
    Returns:
        Generated SQL query string
    """
    llm = ChatGroq(api_key=GROQ_API_KEY, model="openai/gpt-oss-120b")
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
    
    messages = [{"role": "user", "content": question}]
    result = agent.invoke({"messages": messages})
    response = result["messages"][-1].content
    sql_query = extract_sql_query(response)
    
    return sql_query


class SQLSyntaxEvaluator(BaseEvaluator):
    """Evaluator that checks if SQL query has valid syntax"""
    
    def evaluate(self, context: EvaluatorContext) -> EvaluatorOutput:
        sql = str(context.task_output).lower().strip()
        
        # Check if it starts with SELECT
        has_select = sql.startswith('select')
        
        # Check for FROM clause
        has_from = 'from' in sql
        
        # Check for balanced parentheses
        balanced_parens = sql.count('(') == sql.count(')')
        
        is_valid = has_select and has_from and balanced_parens
        
        reason_parts = []
        if not has_select:
            reason_parts.append("missing SELECT")
        if not has_from:
            reason_parts.append("missing FROM")
        if not balanced_parens:
            reason_parts.append("unbalanced parentheses")
        
        reason = "Valid SQL syntax" if is_valid else f"Invalid: {', '.join(reason_parts)}"
        
        return EvaluatorOutput(
            evaluator_name=self.config.name,
            result=is_valid,
            is_passed=is_valid,
            reason=reason,
            print=True,
        )


class SQLKeywordEvaluator(BaseEvaluator):
    """Evaluator that checks if SQL query contains expected keywords"""
    
    def evaluate(self, context: EvaluatorContext) -> EvaluatorOutput:
        sql = str(context.task_output).lower()
        expected_keywords = context.metadata.get("expected_keywords", []) if context.metadata else []
        
        if not expected_keywords:
            return EvaluatorOutput(
                evaluator_name=self.config.name,
                result=1.0,
                is_passed=True,
                reason="No expected keywords specified",
                print=True,
            )
        
        matches = []
        missing = []
        
        for keyword in expected_keywords:
            if keyword.lower() in sql:
                matches.append(keyword)
            else:
                missing.append(keyword)
        
        score = len(matches) / len(expected_keywords) if expected_keywords else 1.0
        is_passed = score >= 0.7
        
        reason = f"Found {len(matches)}/{len(expected_keywords)} keywords"
        if missing:
            reason += f" (missing: {', '.join(missing)})"
        
        return EvaluatorOutput(
            evaluator_name=self.config.name,
            result=score,
            is_passed=is_passed,
            reason=reason,
        )


class SQLCorrectnessEvaluator(BaseEvaluator):
    """Evaluator that compares generated SQL with expected output"""
    
    def evaluate(self, context: EvaluatorContext) -> EvaluatorOutput:
        if not context.expected_output:
            return EvaluatorOutput(
                evaluator_name=self.config.name,
                result=None,
                is_passed=True,
                reason="No expected output provided",
            )
        
        generated = str(context.task_output).lower().strip()
        expected = str(context.expected_output).lower().strip()
        
        # Normalize whitespace for comparison
        generated_normalized = " ".join(generated.split())
        expected_normalized = " ".join(expected.split())
        
        is_match = generated_normalized == expected_normalized
        
        # Calculate similarity score (simple approach)
        if is_match:
            similarity = 1.0
        else:
            # Count matching words
            gen_words = set(generated_normalized.split())
            exp_words = set(expected_normalized.split())
            if len(exp_words) > 0:
                similarity = len(gen_words & exp_words) / len(exp_words)
            else:
                similarity = 0.0
        
        reason = "Exact match" if is_match else f"Similarity: {similarity:.2%}"
        
        return EvaluatorOutput(
            evaluator_name=self.config.name,
            result=similarity,
            is_passed=similarity >= 0.7,
            reason=reason,
            print=True
        )


def create_test_dataset() -> LocalDataset:
    """Create a test dataset with SQL generation examples"""
    return LocalDataset(
        items=[
            DatasetItem(
                input="Show me all users",
                expected_output="SELECT * FROM users",
                metadata={"expected_keywords": ["SELECT", "FROM", "users"]},
            ),
            DatasetItem(
                input="Get all orders with their amounts greater than 100",
                expected_output="SELECT * FROM orders WHERE amount > 100",
                metadata={"expected_keywords": ["SELECT", "FROM", "orders", "WHERE", "amount", ">", "100"]},
            ),
            # DatasetItem(
            #     input="Find the names and emails of users who placed orders",
            #     expected_output="SELECT DISTINCT u.name, u.email FROM users u JOIN orders o ON u.id = o.user_id",
            #     metadata={"expected_keywords": ["SELECT", "FROM", "users", "JOIN", "orders", "name", "email"]},
            # ),
            # DatasetItem(
            #     input="Get the total number of products in each category",
            #     expected_output="SELECT category, COUNT(*) as total FROM products GROUP BY category",
            #     metadata={"expected_keywords": ["SELECT", "COUNT", "FROM", "products", "GROUP BY", "category"]},
            # ),
            # DatasetItem(
            #     input="Show me the top 5 most expensive products",
            #     expected_output="SELECT * FROM products ORDER BY price DESC LIMIT 5",
            #     metadata={"expected_keywords": ["SELECT", "FROM", "products", "ORDER BY", "price", "DESC", "LIMIT", "5"]},
            # ),
            # DatasetItem(
            #     input="List all orders with user names and product details",
            #     expected_output="SELECT o.*, u.name FROM orders o JOIN users u ON o.user_id = u.id",
            #     metadata={"expected_keywords": ["SELECT", "FROM", "orders", "JOIN", "users"]},
            # ),
        ]
    )


def main():
    """Run the SQL evaluator with Netra"""
    
    print("\nSQL Query Evaluator with Netra")
    print("=" * 60)
    
    # Create dataset
    dataset = create_test_dataset()
    
    # Create evaluators
    evaluators = [
        SQLSyntaxEvaluator(
            EvaluatorConfig(
                name="sql_syntax",
                label="SQL Syntax Validator",
                score_type=ScoreType.BOOLEAN,
            )
        ),
        SQLKeywordEvaluator(
            EvaluatorConfig(
                name="sql_keywords",
                label="SQL Keyword Checker",
                score_type=ScoreType.NUMERICAL,
            )
        ),
        SQLCorrectnessEvaluator(
            EvaluatorConfig(
                name="sql_correctness",
                label="SQL Correctness",
                score_type=ScoreType.NUMERICAL,
            )
        ),
    ]
    
    # Run test suite
    print("\nRunning evaluation suite...")
    print("This will test SQL query generation with multiple test cases.\n")
    
    result = Netra.evaluation.run_test_suite(
        name="SQL Agent Evaluation - v1",
        data=dataset,
        task=generate_sql_query,
        evaluators=evaluators,
        max_concurrency=3,
    )

    print(result)
    
    if result:
        print("\n" + "=" * 60)
        print("EVALUATION COMPLETE")
        print("=" * 60)
        print(f"Run ID: {result.get('runId')}")
        print(f"Total Items: {len(result.get('items', []))}")
        print("\nView detailed results in the Netra dashboard!")
        print("=" * 60)
    else:
        print("\nEvaluation failed to complete.")


if __name__ == "__main__":
    main()
