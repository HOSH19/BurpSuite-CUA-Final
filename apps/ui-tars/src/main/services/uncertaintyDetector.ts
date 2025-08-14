/*
 * Copyright (c) 2025 Bytedance, Inc. and its affiliates.
 * SPDX-License-Identifier: Apache-2.0
 */
import { getRAGConfig } from '../config/rag-config';
import { ChatOpenAI } from '@langchain/openai';
import { PromptTemplate } from '@langchain/core/prompts';
import { StringOutputParser } from '@langchain/core/output_parsers';

export interface ActionHistory {
  action: string;
  actionDetails?: string;
  target?: string;
  timestamp: number;
  success: boolean;
}

export interface UncertaintyResult {
  isUncertain: boolean;
  reason: 'confusion_keywords' | 'repeated_actions' | 'llm_analysis' | 'none';
  confidence: number;
  details: string;
  source?: 'user_input' | 'model_response';
}

export class UncertaintyDetector {
  private static instance: UncertaintyDetector;
  private actionHistory: ActionHistory[] = [];
  private readonly maxHistorySize = 10;
  private llmUncertaintyDetector: ChatOpenAI | null = null;
  private uncertaintyPrompt: PromptTemplate | null = null;

  private constructor() {
    this.initializeLLMUncertaintyDetector();
  }

  public static getInstance(): UncertaintyDetector {
    if (!UncertaintyDetector.instance) {
      UncertaintyDetector.instance = new UncertaintyDetector();
    }
    return UncertaintyDetector.instance;
  }

  private log(message: string, ...args: any[]): void {
    if (getRAGConfig().debugMode) {
      console.log(`Uncertainty Detector: ${message}`, ...args);
    }
  }

  private initializeLLMUncertaintyDetector(): void {
    const config = getRAGConfig();

    this.log('Initializing LLM uncertainty detector...');
    this.log('useLLMAnalysis:', config.uncertaintyDetection.useLLMAnalysis);
    this.log('API key available:', !!config.uncertaintyDetection.llmApiKey);

    if (
      config.uncertaintyDetection.useLLMAnalysis &&
      config.uncertaintyDetection.llmApiKey
    ) {
      try {
        this.llmUncertaintyDetector = new ChatOpenAI({
          openAIApiKey: config.uncertaintyDetection.llmApiKey,
          modelName: config.uncertaintyDetection.llmModel || 'gpt-3.5-turbo',
          temperature: 0.1,
        });

        this.uncertaintyPrompt = PromptTemplate.fromTemplate(`
You are an uncertainty detection system specifically designed to analyze AI agent responses. Analyze the following agent response and determine if it indicates uncertainty, confusion, or lack of confidence.

Agent response to analyze: {text}

Consider:
1. Does the agent express confusion, uncertainty, or lack of knowledge?
2. Does the agent ask for clarification or more information?
3. Does the agent indicate they are unsure about something?
4. Does the agent use hedging language or qualifiers?
5. Does the agent say they need to verify, check, or consult something?
6. Does the agent express inability to complete a task?
7. Does the agent suggest they need more context or information?

Respond with a JSON object in this exact format:
{{
  "isUncertain": true/false,
  "confidence": 0.0-1.0,
  "reason": "brief explanation of why uncertainty was detected or not"
}}

Response:`);

        this.log('LLM-based detection initialized');
        this.log('Using model:', config.uncertaintyDetection.llmModel);
      } catch (error) {
        console.error('Failed to initialize LLM detector:', error);
      }
    } else {
      this.log('LLM uncertainty detection not enabled or no API key provided');
    }
  }

  public async detectUncertainty(
    userInput: string,
  ): Promise<UncertaintyResult> {
    const config = getRAGConfig();

    if (!config.uncertaintyDetection.enabled) {
      return {
        isUncertain: false,
        reason: 'none',
        confidence: 0,
        details: 'Uncertainty detection is disabled',
      };
    }

    const confusionResult = this.detectConfusionKeywords(
      userInput,
      'user_input',
    );
    if (confusionResult.isUncertain) {
      return confusionResult;
    }

    const repeatedActionResult = this.detectRepeatedActions();
    if (repeatedActionResult.isUncertain) {
      return repeatedActionResult;
    }

    return {
      isUncertain: false,
      reason: 'none',
      confidence: 0,
      details: 'No uncertainty detected',
    };
  }

  public async detectModelUncertainty(
    modelResponse: string,
  ): Promise<UncertaintyResult> {
    const config = getRAGConfig();

    if (!config.uncertaintyDetection.enabled) {
      this.log('Detection disabled');
      return {
        isUncertain: false,
        reason: 'none',
        confidence: 0,
        details: 'Uncertainty detection is disabled',
      };
    }

    this.log('Analyzing model response for uncertainty...');
    this.log('Response length:', modelResponse.length, 'chars');

    if (
      config.uncertaintyDetection.useLLMAnalysis &&
      this.llmUncertaintyDetector &&
      this.uncertaintyPrompt
    ) {
      this.log(
        'LLM analysis enabled, sending to LLM for uncertainty detection...',
      );
      try {
        const llmResult = await this.detectUncertaintyWithLLM(
          modelResponse,
          'model_response',
        );

        this.log('LLM analysis result:', {
          isUncertain: llmResult.isUncertain,
          reason: llmResult.reason,
          confidence: llmResult.confidence,
          details: llmResult.details,
        });

        if (llmResult.isUncertain) {
          return llmResult;
        }
      } catch (error) {
        console.error('LLM analysis failed:', error);
        this.log('Falling back to keyword-based detection');
      }
    } else {
      this.log('LLM analysis not available, using keyword-based detection');
    }

    const confusionResult = this.detectConfusionKeywords(
      modelResponse,
      'model_response',
    );
    if (confusionResult.isUncertain) {
      this.log('Keyword-based uncertainty detected:', confusionResult.details);
      return confusionResult;
    }

    const repeatedActionResult = this.detectRepeatedActions();
    if (repeatedActionResult.isUncertain) {
      this.log(
        'Repeated action uncertainty detected:',
        repeatedActionResult.details,
      );
      return repeatedActionResult;
    }

    this.log('No uncertainty detected in model response');
    return {
      isUncertain: false,
      reason: 'none',
      confidence: 0,
      details: 'No model uncertainty detected',
    };
  }

  private detectConfusionKeywords(
    text: string,
    source: 'user_input' | 'model_response',
  ): UncertaintyResult {
    const config = getRAGConfig();
    const input = text.toLowerCase();

    for (const keyword of config.uncertaintyDetection.confusionKeywords) {
      if (input.includes(keyword.toLowerCase())) {
        return {
          isUncertain: true,
          reason: 'confusion_keywords',
          confidence: 0.8,
          details: `Detected confusion keyword: "${keyword}"`,
          source,
        };
      }
    }

    return {
      isUncertain: false,
      reason: 'none',
      confidence: 0,
      details: 'No confusion keywords detected',
      source,
    };
  }

  private detectRepeatedActions(): UncertaintyResult {
    const config = getRAGConfig();

    if (!config.uncertaintyDetection.detectRepeatedActions) {
      return {
        isUncertain: false,
        reason: 'none',
        confidence: 0,
        details: 'Repeated action detection is disabled',
      };
    }

    const threshold = config.uncertaintyDetection.repeatedActionThreshold;
    const recentActions = this.actionHistory
      .slice(-threshold - 1)
      .filter((action) => action.success === false);

    if (recentActions.length >= threshold) {
      const actionTargetCounts = new Map<string, number>();
      for (const action of recentActions) {
        const key = action.target
          ? `${action.action}:${action.target}`
          : action.action;
        actionTargetCounts.set(key, (actionTargetCounts.get(key) || 0) + 1);
      }

      for (const [actionTarget, count] of actionTargetCounts) {
        if (count >= threshold) {
          const [action, target] = actionTarget.split(':');
          const details = target
            ? `Action "${action}" on target "${target}" was repeated ${count} times consecutively`
            : `Action "${action}" was repeated ${count} times consecutively`;

          return {
            isUncertain: true,
            reason: 'repeated_actions',
            confidence: 0.9,
            details,
          };
        }
      }
    }

    return {
      isUncertain: false,
      reason: 'none',
      confidence: 0,
      details: 'No repeated actions detected',
    };
  }

  private async detectUncertaintyWithLLM(
    text: string,
    source: 'user_input' | 'model_response',
  ): Promise<UncertaintyResult> {
    if (!this.llmUncertaintyDetector || !this.uncertaintyPrompt) {
      this.log('LLM components not available');
      return {
        isUncertain: false,
        reason: 'none',
        confidence: 0,
        details: 'LLM uncertainty detection not available',
        source,
      };
    }

    this.log('Making LLM call for uncertainty detection...');
    this.log('LLM Model:', this.llmUncertaintyDetector.modelName);

    try {
      const chain = this.uncertaintyPrompt
        .pipe(this.llmUncertaintyDetector)
        .pipe(new StringOutputParser());

      this.log('Sending request to LLM...');
      const startTime = Date.now();
      const response = await chain.invoke({ text });
      const endTime = Date.now();

      this.log('LLM response received in', endTime - startTime, 'ms');
      this.log('Raw LLM response:', response);

      const result = JSON.parse(response);
      this.log('Parsed LLM result:', result);

      return {
        isUncertain: result.isUncertain,
        reason: result.isUncertain ? 'llm_analysis' : 'none',
        confidence: result.confidence || 0,
        details: result.reason || 'LLM analysis completed',
        source,
      };
    } catch (error) {
      console.error('Failed to parse LLM response:', error);
      return {
        isUncertain: false,
        reason: 'none',
        confidence: 0,
        details: 'LLM analysis failed',
        source,
      };
    }
  }

  public recordAction(
    action: string,
    success: boolean,
    actionDetails?: string,
    target?: string,
  ): void {
    this.actionHistory.push({
      action,
      actionDetails,
      target,
      timestamp: Date.now(),
      success,
    });

    if (this.actionHistory.length > this.maxHistorySize) {
      this.actionHistory = this.actionHistory.slice(-this.maxHistorySize);
    }

    const targetInfo = target ? ` on "${target}"` : '';
    const detailsInfo = actionDetails ? ` (${actionDetails})` : '';
    this.log(
      `Recorded action "${action}"${targetInfo}${detailsInfo} (success: ${success})`,
    );
  }

  public clearHistory(): void {
    this.actionHistory = [];
    this.log('Action history cleared');
  }

  public getActionHistory(): ActionHistory[] {
    return [...this.actionHistory];
  }
}
