import { RAGService } from '../../../ragService';

export interface RAGIntegrationOptions {
  enabled?: boolean;
  maxResults?: number;
  debugMode?: boolean;
}

export class RAGIntegration {
  private static instance: RAGIntegration;
  private ragService: RAGService;
  private options: RAGIntegrationOptions;

  private constructor(options: RAGIntegrationOptions = {}) {
    this.options = {
      enabled: true,
      maxResults: 3,
      debugMode: false,
      ...options,
    };

    this.ragService = RAGService.getInstance();

    if (this.options.debugMode) {
      console.log('RAG Integration initialized with options:', this.options);
    }
  }

  public static getInstance(options?: RAGIntegrationOptions): RAGIntegration {
    if (!RAGIntegration.instance) {
      RAGIntegration.instance = new RAGIntegration(options);
    }
    return RAGIntegration.instance;
  }

  public async enhanceSystemPrompt(systemPrompt: string): Promise<string> {
    if (!this.options.enabled) {
      return systemPrompt;
    }

    try {
      const ragContext = await this.ragService.getRAGContext(systemPrompt);

      if (ragContext) {
        const enhancedPrompt = `${systemPrompt}

${ragContext}

Use the provided context to enhance your responses with relevant knowledge from the database.`;

        if (this.options.debugMode) {
          console.log('RAG DEBUG: Context injected successfully');
          console.log('RAG DEBUG: Enhanced prompt length:', enhancedPrompt.length);
        }

        return enhancedPrompt;
      } else {
        if (this.options.debugMode) {
          console.log('RAG DEBUG: No relevant context found');
        }
        return systemPrompt;
      }
    } catch (error) {
      if (this.options.debugMode) {
        console.log('RAG DEBUG: Error getting context:', error);
      }
      return systemPrompt;
    }
  }

  public async queryRAG(query: string, nResults?: number): Promise<any[]> {
    if (!this.options.enabled) {
      return [];
    }

    try {
      const results = await this.ragService.queryRAG(query, nResults || this.options.maxResults);

      if (this.options.debugMode) {
        console.log('RAG DEBUG: Query results:', results.length, 'items found');
      }

      return results;
    } catch (error) {
      if (this.options.debugMode) {
        console.log('RAG DEBUG: Query error:', error);
      }
      return [];
    }
  }

  public setEnabled(enabled: boolean): void {
    this.options.enabled = enabled;
    if (this.options.debugMode) {
      console.log('RAG DEBUG: Integration', enabled ? 'enabled' : 'disabled');
    }
  }

  public setDebugMode(debug: boolean): void {
    this.options.debugMode = debug;
    console.log('RAG DEBUG: Debug mode', debug ? 'enabled' : 'disabled');
  }
}
