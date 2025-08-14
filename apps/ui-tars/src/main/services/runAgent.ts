/**
 * Copyright (c) 2025 Bytedance, Inc. and its affiliates.
 * SPDX-License-Identifier: Apache-2.0
 */
import assert from 'assert';

import { logger } from '@main/logger';
import { StatusEnum } from '@ui-tars/shared/types';
import { type ConversationWithSoM } from '@main/shared/types';
import { GUIAgent, type GUIAgentConfig } from '@ui-tars/sdk';
import { markClickPosition } from '@main/utils/image';
import { UTIOService } from '@main/services/utio';
import { NutJSElectronOperator } from '../agent/operator';
import {
  createRemoteBrowserOperator,
  RemoteComputerOperator,
} from '../remote/operators';
import {
  DefaultBrowserOperator,
  RemoteBrowserOperator,
} from '@ui-tars/operator-browser';
import { showPredictionMarker } from '@main/window/ScreenMarker';
import { SettingStore } from '@main/store/setting';
import { AppState, Operator } from '@main/store/types';
import { GUIAgentManager } from '../ipcRoutes/agent';
import { checkBrowserAvailability } from './browserCheck';
import {
  getModelVersion,
  getSpByModelVersion,
  beforeAgentRun,
  afterAgentRun,
  getLocalBrowserSearchEngine,
} from '../utils/agent';
import { FREE_MODEL_BASE_URL } from '../remote/shared';
import { getAuthHeader } from '../remote/auth';
import { ProxyClient } from '../remote/proxyClient';
import { UITarsModelConfig } from '@ui-tars/sdk/core';

import { RAGService } from './ragService';
import {
  getRAGConfig,
  isRAGEnabled,
  isStaticRAGEnabled,
  isDynamicRAGEnabled,
} from '../config/rag-config';

let storedRAGContext: string | null = null;

export const runAgent = async (
  setState: (state: AppState) => void,
  getState: () => AppState,
) => {
  logger.info('runAgent');
  const settings = SettingStore.getStore();
  const { instructions, abortController } = getState();
  assert(instructions, 'instructions is required');

  const language = settings.language ?? 'en';

  logger.info('settings.operator', settings.operator);

  const handleData: GUIAgentConfig<NutJSElectronOperator>['onData'] = async ({
    data,
  }) => {
    const lastConv = getState().messages[getState().messages.length - 1];
    const { status, conversations, ...restUserData } = data;
    logger.info('[onGUIAgentData] status', status, conversations.length);

    if (isRAGEnabled() && isDynamicRAGEnabled() && conversations.length > 0) {
      try {
        const ragService = RAGService.getInstance();

        const latestConversation = conversations[conversations.length - 1];
        if (latestConversation.from === 'gpt' && latestConversation.value) {
          const conditionalResult =
            await ragService.shouldUseRAGForModelResponse(
              latestConversation.value,
            );

          if (
            conditionalResult.shouldUseRAG &&
            conditionalResult.uncertaintyResult
          ) {
            logger.info(
              `RAG: LLM uncertainty detected: ${conditionalResult.uncertaintyResult.details}`,
            );

            const ragContext = await ragService.getRAGContext(
              latestConversation.value,
              'llm_response',
            );

            if (ragContext) {
              storedRAGContext = ragContext;
              logger.info('RAG: Context stored for next iteration');

              if (getRAGConfig().debugMode) {
                console.log('RAG DEBUG: Context stored for next iteration');
              }
            }
          }
        }

        if (
          latestConversation.predictionParsed &&
          latestConversation.predictionParsed.length > 0
        ) {
          const actions = latestConversation.predictionParsed;
          for (const action of actions) {
            const isSuccess = status !== StatusEnum.ERROR;

            const actionType = action.action_type;
            const actionInputs = action.action_inputs || {};

            let target: string | undefined;
            if (actionInputs && typeof actionInputs === 'object') {
              target =
                (actionInputs as any).selector ||
                (actionInputs as any).elementId ||
                (actionInputs as any).url ||
                (actionInputs as any).content;
            }

            const actionDetails = getActionDetails(actionType, actionInputs);

            ragService.recordAction(
              actionType,
              isSuccess,
              actionDetails,
              target,
            );
          }
        }
      } catch (error) {
        logger.error('RAG: Failed to check LLM response uncertainty:', error);
      }
    }

    const conversationsWithSoM: ConversationWithSoM[] = await Promise.all(
      conversations.map(async (conv) => {
        const { screenshotContext, predictionParsed } = conv;
        if (
          lastConv?.screenshotBase64 &&
          screenshotContext?.size &&
          predictionParsed
        ) {
          const screenshotBase64WithElementMarker = await markClickPosition({
            screenshotContext,
            base64: lastConv?.screenshotBase64,
            parsed: predictionParsed,
          }).catch((e) => {
            logger.error('[markClickPosition error]:', e);
            return '';
          });
          return {
            ...conv,
            screenshotBase64WithElementMarker,
          };
        }
        return conv;
      }),
    ).catch((e) => {
      logger.error('[conversationsWithSoM error]:', e);
      return conversations;
    });

    const {
      screenshotBase64,
      predictionParsed,
      screenshotContext,
      screenshotBase64WithElementMarker,
      ...rest
    } = conversationsWithSoM?.[conversationsWithSoM.length - 1] || {};
    logger.info(
      '[onGUIAgentData] ======data======\n',
      predictionParsed,
      screenshotContext,
      rest,
      status,
      '\n========',
    );

    if (
      settings.operator === Operator.LocalComputer &&
      predictionParsed?.length &&
      screenshotContext?.size &&
      !abortController?.signal?.aborted
    ) {
      showPredictionMarker(predictionParsed, screenshotContext);
    }

    setState({
      ...getState(),
      status,
      restUserData,
      messages: [...(getState().messages || []), ...conversationsWithSoM],
    });
  };

  let operatorType: 'computer' | 'browser' = 'computer';
  let operator:
    | NutJSElectronOperator
    | DefaultBrowserOperator
    | RemoteComputerOperator
    | RemoteBrowserOperator;

  switch (settings.operator) {
    case Operator.LocalComputer:
      operator = new NutJSElectronOperator();
      operatorType = 'computer';
      break;
    case Operator.LocalBrowser:
      await checkBrowserAvailability();
      const { browserAvailable } = getState();
      if (!browserAvailable) {
        setState({
          ...getState(),
          status: StatusEnum.ERROR,
          errorMsg:
            'Browser is not available. Please install Chrome and try again.',
        });
        return;
      }

      operator = await DefaultBrowserOperator.getInstance(
        false,
        false,
        false,
        getState().status === StatusEnum.CALL_USER,
        getLocalBrowserSearchEngine(settings.searchEngineForBrowser),
      );
      operatorType = 'browser';
      break;
    case Operator.RemoteComputer:
      operator = await RemoteComputerOperator.create();
      operatorType = 'computer';
      break;
    case Operator.RemoteBrowser:
      operator = await createRemoteBrowserOperator();
      operatorType = 'browser';
      break;
    default:
      break;
  }

  let modelVersion = getModelVersion(settings.vlmProvider);
  let modelConfig: UITarsModelConfig = {
    baseURL: settings.vlmBaseUrl,
    apiKey: settings.vlmApiKey,
    model: settings.vlmModelName,
    useResponsesApi: settings.useResponsesApi,
  };
  let modelAuthHdrs: Record<string, string> = {};

  if (
    settings.operator === Operator.RemoteComputer ||
    settings.operator === Operator.RemoteBrowser
  ) {
    const useResponsesApi = await ProxyClient.getRemoteVLMResponseApiSupport();
    modelConfig = {
      baseURL: FREE_MODEL_BASE_URL,
      apiKey: '',
      model: '',
      useResponsesApi,
    };
    modelAuthHdrs = await getAuthHeader();
    modelVersion = await ProxyClient.getRemoteVLMProvider();
  }

  let systemPrompt = getSpByModelVersion(modelVersion, language, operatorType);

  if (isRAGEnabled()) {
    try {
      const ragService = RAGService.getInstance();

      let ragContext: string | null = null;

      if (storedRAGContext) {
        ragContext = storedRAGContext;
        logger.info('RAG: Using stored context from uncertainty detection');

        if (getRAGConfig().debugMode) {
          console.log(
            'RAG DEBUG: Using stored context from uncertainty detection',
          );
        }
      } else if (isStaticRAGEnabled()) {
        ragContext = await ragService.getRAGContext(instructions, 'user_input');
      } else {
        if (getRAGConfig().debugMode) {
          console.log(
            'RAG DEBUG: Dynamic RAG - no initial context, will query on uncertainty',
          );
        }
      }

      if (ragContext) {
        systemPrompt = `${systemPrompt}

${ragContext}

Use the provided context to enhance your responses with relevant knowledge from the database.`;

        logger.info('RAG: Context injected into system prompt');

        if (getRAGConfig().debugMode) {
          console.log('RAG DEBUG: Context injected successfully');
        }

        storedRAGContext = null;
      } else {
        if (getRAGConfig().debugMode) {
          console.log(
            'RAG DEBUG: No relevant context found or RAG not triggered',
          );
        }
      }
    } catch (error) {
      logger.error('RAG: Failed to get context:', error);

      if (getRAGConfig().debugMode) {
        console.log('RAG DEBUG: Error getting context:', error);
      }
    }
  }

  const guiAgent = new GUIAgent({
    model: modelConfig,
    systemPrompt: systemPrompt,
    logger,
    signal: abortController?.signal,
    operator: operator!,
    onData: handleData,
    onError: (params) => {
      const { error } = params;
      logger.error('[onGUIAgentError]', settings, error);
      setState({
        ...getState(),
        status: StatusEnum.ERROR,
        errorMsg: JSON.stringify({
          status: error?.status,
          message: error?.message,
          stack: error?.stack,
        }),
      });
    },
    retry: {
      model: {
        maxRetries: 5,
      },
      screenshot: {
        maxRetries: 5,
      },
      execute: {
        maxRetries: 1,
      },
    },
    maxLoopCount: settings.maxLoopCount,
    loopIntervalInMs: settings.loopIntervalInMs,
    uiTarsVersion: modelVersion,
  });

  GUIAgentManager.getInstance().setAgent(guiAgent);
  UTIOService.getInstance().sendInstruction(instructions);

  const { sessionHistoryMessages } = getState();

  beforeAgentRun(settings.operator);

  const startTime = Date.now();

  await guiAgent
    .run(instructions, sessionHistoryMessages, modelAuthHdrs)
    .catch((e) => {
      logger.error('[runAgentLoop error]', e);
      setState({
        ...getState(),
        status: StatusEnum.ERROR,
        errorMsg: e.message,
      });
    });

  logger.info('[runAgent Totoal cost]: ', (Date.now() - startTime) / 1000, 's');

  afterAgentRun(settings.operator);
};

function getActionDetails(actionType: string, actionInputs: any): string {
  if (!actionInputs) return actionType;

  switch (actionType) {
    case 'click':
      return `Click on ${actionInputs.selector || 'element'}`;
    case 'type':
      return `Type "${actionInputs.content || ''}" in ${actionInputs.selector || 'input field'}`;
    case 'navigate':
      return `Navigate to ${actionInputs.url || 'URL'}`;
    case 'scroll':
      return `Scroll ${actionInputs.direction || 'direction'}`;
    case 'key_press':
      return `Press key ${actionInputs.key || actionInputs.hotkey || 'key'}`;
    default:
      return `${actionType} action`;
  }
}
