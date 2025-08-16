import dotenv from "dotenv";
dotenv.config();

import { MemoryVectorStore } from "langchain/vectorstores/memory";
import { GeminiEmbeddings } from "./GeminiEmbeddings.js";
import { GoogleGenerativeAI } from "@google/generative-ai";

// 1. Sample Documents
const documents = [
  { pageContent: "Employees are entitled to 20 paid leaves per year." },
  { pageContent: "Office timings are 9 AM to 6 PM, Monday to Friday." },
  { pageContent: "Employees get health insurance benefits after 6 months." }
];

// 2. Use Gemini Embeddings
const embeddings = new GeminiEmbeddings(process.env.GEMINI_API_KEY);
const vectorStore = await MemoryVectorStore.fromDocuments(documents, embeddings);

// 3. User Query
const query = "How many paid leaves do I get in a year?";

// 4. Retrieve Relevant Document
const results = await vectorStore.similaritySearch(query, 1);
const context = results.map(r => r.pageContent).join("\n");

// 5. Gemini API for Answer
const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);
const model = genAI.getGenerativeModel({ model: "gemini-2.5-pro" });

// 6. Create Prompt
const prompt = `Context: ${context}\n\nQuestion: ${query}\nAnswer:`;
const response = await model.generateContent(prompt);

// 7. Print Answer
console.log("User Question:", query);
console.log("AI Answer:", response.response.text());
