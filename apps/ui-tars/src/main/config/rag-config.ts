/*
 * RAG Configuration
 *
 * This file contains all RAG-related configuration settings.
 * Modify these values to control RAG behaviour in the application.
 */

export interface RAGConfig {
  staticRAG: boolean;
  dynamicRAG: boolean;
  maxResults: number;
  debugMode: boolean;
  databasePath: string;
  minRelevanceThreshold: number;

  uncertaintyDetection: {
    enabled: boolean;
    confusionKeywords: string[];
    detectRepeatedActions: boolean;
    repeatedActionThreshold: number;
    useLLMAnalysis: boolean;
    llmApiKey?: string;
    llmModel?: string;
  };
}

/*
 * Main RAG configuration:
 * controls static/dynamic RAG,
 * database path,
 * debug mode,
 * uncertainty detection (keywords, repeated actions, LLM analysis).
 */
export const RAG_CONFIG: RAGConfig = {
  staticRAG: false,
  dynamicRAG: true,
  maxResults: 3,
  debugMode: true,
  databasePath: 'src/main/resources/rag_data/chroma_db',
  minRelevanceThreshold: 0.1,
  uncertaintyDetection: {
    enabled: true,
    confusionKeywords: [
      "i don't understand",
      "i'm confused",
      "i'm not sure",
      "i don't know",
      "i'm uncertain",
      "i'm lost",
      "this doesn't make sense",
      "i can't determine",
      "i'm unable to",
      "i don't have enough information",
      'i need more context',
      "i'm not certain",
      "i'm not confident",
    ],
    detectRepeatedActions: true,
    repeatedActionThreshold: 2,
    useLLMAnalysis: true,
    llmApiKey: '',
    llmModel: 'gpt-4o',
  },
};

export function getRAGConfig(): RAGConfig {
  return RAG_CONFIG;
}

export function isRAGEnabled(): boolean {
  return RAG_CONFIG.staticRAG || RAG_CONFIG.dynamicRAG;
}

export function isStaticRAGEnabled(): boolean {
  return RAG_CONFIG.staticRAG;
}

export function isDynamicRAGEnabled(): boolean {
  return RAG_CONFIG.dynamicRAG;
}

export function updateRAGConfig(config: Partial<RAGConfig>): void {
  Object.assign(RAG_CONFIG, config);
}
