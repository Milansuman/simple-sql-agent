import {z} from "zod";
import * as readline from "readline/promises";

import { createAgent, AIMessage, HumanMessage } from "langchain";
import { ChatGroq } from "@langchain/groq";
import { tool } from "@langchain/core/tools";

const llm = new ChatGroq({
    model: "llama-3.3-70b-versatile",
    apiKey: process.env.GROQ_API_KEY!,
});

// Define a tool to get database schema information
const getSchemaInfo = tool(
    async ({ tableName }) => {
        // Example schema - in a real app, this would query actual database
        const schemas = {
            users: "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, email TEXT, created_at TIMESTAMP)",
            orders: "CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER, product TEXT, amount DECIMAL, order_date TIMESTAMP)",
            products: "CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, price DECIMAL, category TEXT, stock INTEGER)"
        };
        
        if (tableName === "all") {
            return `Available tables: ${Object.keys(schemas).join(", ")}\n\n${Object.values(schemas).join("\n\n")}`;
        }
        
        return schemas[tableName as keyof typeof schemas] || "Table not found. Available tables: " + Object.keys(schemas).join(", ");
    },
    {
        name: "get_schema_info",
        description: "Get the schema information for database tables. Pass 'all' to see all tables, or pass a specific table name (users, orders, products).",
        schema: z.object({
            tableName: z.string().describe("The name of the table to get schema for, or 'all' for all tables")
        })
    }
);

const agent = createAgent({
    model: llm,
    tools: [getSchemaInfo],
    systemPrompt: `You are a SQL query generation assistant. Your job is to:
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

Provide the final SQL query in a code block.`
});

const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout
});

console.log("SQL Agent initialized. Ask me to generate SQL queries!");
console.log("Type 'exit' to quit.\n");

let messages: (AIMessage | HumanMessage)[] = [];

while(true){
    const question = await rl.question("You: ");
    
    if (question.toLowerCase() === "exit") {
        console.log("Goodbye!");
        rl.close();
        break;
    }
    
    if (!question.trim()) continue;
    
    messages.push(new HumanMessage(question));
    
    const result = await agent.invoke({
        messages
    });
    
    const lastMessage = result.messages[result.messages.length - 1];
    console.log("\nAgent:", lastMessage!.content, "\n");
    
    messages = result.messages as (AIMessage | HumanMessage)[];
}