import { spawn } from 'child_process';
import path from 'path';
import {
  getRAGConfig,
  isStaticRAGEnabled,
  isDynamicRAGEnabled,
} from '../config/rag-config';
import { UncertaintyDetector, UncertaintyResult } from './uncertaintyDetector';

export interface RAGContext {
  context: string;
  relevance: number;
  source?: string;
}

export interface ConditionalRAGResult {
  shouldUseRAG: boolean;
  reason: 'static' | 'dynamic_uncertainty' | 'disabled' | 'no_uncertainty';
  uncertaintyResult?: UncertaintyResult;
  context?: string;
}

export class RAGService {
  private static instance: RAGService;
  private readonly pythonPath: string;
  private readonly ragScriptPath: string;
  private uncertaintyDetector: UncertaintyDetector;

  private constructor() {
    this.pythonPath = 'python';
    this.ragScriptPath = this.resolveRAGScriptPath();
    this.uncertaintyDetector = UncertaintyDetector.getInstance();
  }

  private resolveRAGScriptPath(): string {
    const currentDir = __dirname;

    if (currentDir.includes('dist')) {
      return path
        .join(currentDir, '../../src/main/services/rag_utils.py')
        .replace(/\\/g, '/');
    } else {
      return path.join(currentDir, 'rag_utils.py').replace(/\\/g, '/');
    }
  }

  public static getInstance(): RAGService {
    if (!RAGService.instance) {
      RAGService.instance = new RAGService();
    }
    return RAGService.instance;
  }

  public async shouldUseRAG(userInput: string): Promise<ConditionalRAGResult> {
    if (isStaticRAGEnabled()) {
      return {
        shouldUseRAG: true,
        reason: 'static',
        context: 'Static RAG mode is enabled - always query knowledge base',
      };
    }

    if (isDynamicRAGEnabled()) {
      const uncertaintyResult =
        await this.uncertaintyDetector.detectUncertainty(userInput);

      if (uncertaintyResult.isUncertain) {
        return {
          shouldUseRAG: true,
          reason: 'dynamic_uncertainty',
          uncertaintyResult,
          context: `Dynamic RAG triggered: ${uncertaintyResult.details}`,
        };
      } else {
        return {
          shouldUseRAG: false,
          reason: 'no_uncertainty',
          uncertaintyResult,
          context: 'Dynamic RAG mode enabled but no uncertainty detected',
        };
      }
    }

    return {
      shouldUseRAG: false,
      reason: 'disabled',
      context: 'Neither static nor dynamic RAG is enabled',
    };
  }

  public async shouldUseRAGForModelResponse(
    modelResponse: string,
  ): Promise<ConditionalRAGResult> {
    if (isStaticRAGEnabled()) {
      return {
        shouldUseRAG: true,
        reason: 'static',
        context: 'Static RAG mode is enabled - always query knowledge base',
      };
    }

    if (isDynamicRAGEnabled()) {
      const uncertaintyResult =
        await this.uncertaintyDetector.detectModelUncertainty(modelResponse);

      if (uncertaintyResult.isUncertain) {
        return {
          shouldUseRAG: true,
          reason: 'dynamic_uncertainty',
          uncertaintyResult,
          context: `Dynamic RAG triggered by model uncertainty: ${uncertaintyResult.details}`,
        };
      } else {
        return {
          shouldUseRAG: false,
          reason: 'no_uncertainty',
          uncertaintyResult,
          context: 'Dynamic RAG mode enabled but no model uncertainty detected',
        };
      }
    }

    return {
      shouldUseRAG: false,
      reason: 'disabled',
      context: 'Neither static nor dynamic RAG is enabled',
    };
  }

  public async queryRAG(
    query: string,
    nResults: number = 5,
  ): Promise<RAGContext[]> {
    const pythonScript = this.buildPythonScript(query, nResults);

    return new Promise((resolve, reject) => {
      const pythonProcess = spawn(this.pythonPath, ['-c', pythonScript]);
      let output = '';
      let errorOutput = '';

      pythonProcess.stdout.on('data', (data) => {
        output += data.toString();
      });

      pythonProcess.stderr.on('data', (data) => {
        errorOutput += data.toString();
      });

      pythonProcess.on('close', (code) => {
        if (code === 0) {
          try {
            const contexts = this.parseRAGResults(output);
            resolve(contexts);
          } catch (error) {
            console.error('Failed to parse RAG results:', error);
            resolve([]);
          }
        } else {
          console.error('RAG query failed:', errorOutput);
          reject(new Error(`RAG query failed: ${errorOutput}`));
        }
      });
    });
  }

  private buildPythonScript(query: string, nResults: number): string {
    const escapedQuery = query.replace(/'/g, "\\'");

    return `
import sys
import os
import json

script_dir = os.path.dirname('${this.ragScriptPath}')
sys.path.append(script_dir)

try:
    from rag_utils import query_collection, get_chroma_client, get_or_create_collection
    
    db_path = os.path.abspath(os.path.join(script_dir, '../resources/rag_data/chroma_db'))
    
    client = get_chroma_client(db_path)
    collection = get_or_create_collection(client, 'docs')
    
    query_text = '${escapedQuery}'
    results = query_collection(collection, query_text, ${nResults})
    
    contexts = []
    if results['documents'][0]:
        for doc, metadata, distance in zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0]
        ):
            contexts.append({
                'context': doc,
                'relevance': 1 - distance,
                'source': metadata.get('source', 'Unknown') if metadata else 'Unknown'
            })
    
    print('RAG_RESULTS:' + json.dumps(contexts))
    
except Exception as e:
    print('RAG_ERROR:' + str(e))
    sys.exit(1)
    `;
  }

  private parseRAGResults(output: string): RAGContext[] {
    const match = output.match(/RAG_RESULTS:(.+)/);
    if (match && match[1]) {
      return JSON.parse(match[1]);
    }
    return [];
  }

  public async getRAGContext(
    text: string,
    checkType: 'user_input' | 'llm_response' = 'user_input',
  ): Promise<string> {
    try {
      const conditionalResult =
        checkType === 'llm_response'
          ? await this.shouldUseRAGForModelResponse(text)
          : await this.shouldUseRAG(text);

      if (!conditionalResult.shouldUseRAG) {
        if (getRAGConfig().debugMode) {
          console.log(`RAG: Skipped - ${conditionalResult.context}`);
        }
        return '';
      }

      if (getRAGConfig().debugMode) {
        console.log(`RAG: Triggered - ${conditionalResult.context}`);
        if (conditionalResult.uncertaintyResult) {
          console.log(
            `RAG: Uncertainty - ${conditionalResult.uncertaintyResult.details} (confidence: ${conditionalResult.uncertaintyResult.confidence})`,
          );
        }
      }

      const contexts = await this.queryRAG(text, 3);

      if (contexts.length === 0) {
        return '';
      }

      const config = getRAGConfig();
      const relevantContexts = contexts.filter(
        (ctx) => ctx.relevance >= config.minRelevanceThreshold,
      );

      if (relevantContexts.length === 0) {
        return '';
      }

      const contextString = this.buildContextString(relevantContexts);

      if (getRAGConfig().debugMode) {
        console.log(
          `RAG: Found ${relevantContexts.length} relevant contexts (${contextString.length} chars)`,
        );
      }

      return contextString;
    } catch (error) {
      console.error('RAG Error:', error);
      return '';
    }
  }

  private buildContextString(contexts: RAGContext[]): string {
    let contextString = '\n\n## RELEVANT CONTEXT FROM KNOWLEDGE BASE:\n';

    contexts.forEach((ctx, index) => {
      contextString += `\n**Context ${index + 1}** (Relevance: ${ctx.relevance.toFixed(2)}, Source: ${ctx.source}):\n`;
      contextString += `${ctx.context}\n`;
    });

    contextString +=
      '\nUse this context to provide more accurate and helpful responses.\n';
    return contextString;
  }

  public recordAction(
    action: string,
    success: boolean,
    actionDetails?: string,
    target?: string,
  ): void {
    this.uncertaintyDetector.recordAction(
      action,
      success,
      actionDetails,
      target,
    );
  }

  public clearUncertaintyHistory(): void {
    this.uncertaintyDetector.clearHistory();
  }

  public getUncertaintyHistory() {
    return this.uncertaintyDetector.getActionHistory();
  }
}
