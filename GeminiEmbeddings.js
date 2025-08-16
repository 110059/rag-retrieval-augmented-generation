import { GoogleGenerativeAI } from "@google/generative-ai";

export class GeminiEmbeddings {
  constructor(apiKey) {
    this.client = new GoogleGenerativeAI(apiKey);
    this.model = this.client.getGenerativeModel({ model: "embedding-001" });
  }

  async embedDocuments(documents) {
    return Promise.all(
      documents.map(doc =>
        this.embedQuery(doc.pageContent || doc)
      )
    );
  }

  async embedQuery(text) {
    const result = await this.model.embedContent({ content: { parts: [{ text }] } });
    return result.embedding.values;
  }
}
