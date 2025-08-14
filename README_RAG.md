# RAG in UI-TARS Implementation

This README explains the RAG system implemented in the UI-TARS desktop application, which provides both static and dynamic approaches to increase Agent's response accuracy by supplementing relevant knowledge base context.

## Overview

The RAG framework retrieves relevant information from a ChromaDB database and appends it to the system prompt to improve response quality and accuracy. 

Firstly, the ChromaDB collection was derived from using [Crawl4AI Repository](https://github.com/unclecode/crawl4ai), which I used to crawl [Burpsuite Documentation](https://portswigger.net/web-security/learning-paths/server-side-vulnerabilities-apprentice). This was done recursively until max_depth=3 for each link on the URL site map. Afterwards, the ChromaDB files were migrated and integrated into the UI-TARS repository. 

It supports two modes:
- **Static RAG**: Always queries the knowledge base at the start of the agentic cycle for every user input
- **Dynamic RAG**: Only queries the knowledge base when uncertainty is detected

## Configuration

Key configuration options in `rag-config.ts`:

```typescript
export const RAG_CONFIG: RAGConfig = {
  staticRAG: false,          
  dynamicRAG: true,           
  maxResults: 3,             
  debugMode: true,
  databasePath: [...]           
  minRelevanceThreshold: 0.1, 
  
  uncertaintyDetection: {
    enabled: true,            
    confusionKeywords: [...],  
    detectRepeatedActions: true, 
    repeatedActionThreshold: 2,  
    useLLMAnalysis: true,      
    llmApiKey: "...",          
    llmModel: "gpt-4" 
  }
};
```

## Architecture

### Core Components

1. **RAGService** (`ragService.ts`): Main service orchestrating RAG operations
2. **UncertaintyDetector** (`uncertaintyDetector.ts`): Detects when Agent's responses indicate uncertainty
3. **RAG Utils** (`rag_utils.py`): Python backend for ChromaDB operations
4. **Configuration** (`rag-config.ts`): Centralised modular RAG settings

## RAG Modes

### Static RAG

**Purpose**: Provides consistent knowledge base context for every interaction. Improves accuracy slightly but time consuming at the beginning. 

**Behavior**:
- Always queries the knowledge base before processing user input
- Injects relevant context into the system prompt
- Ensures model has access to knowledge base information regardless of input

**Code Segment in runAgent.ts**:
```typescript
if (isStaticRAGEnabled()) {
  ragContext = await ragService.getRAGContext(instructions, 'user_input');
}

if (ragContext) {
  systemPrompt = `${systemPrompt}\n\n${ragContext}\n\nUse the provided context to enhance your responses with relevant knowledge from the database.`;
}
```

### Dynamic RAG

**Purpose**: Provides context only when needed. Decreases model's response time while having the option to increase accuracy when needed. 

**Behavior**:
- Triggers RAG queries only when uncertainty is detected in model's responses
- Stores context for the next iteration to improve subsequent responses


**Code Segment in runAgent.ts**:
```typescript
if (latestConversation.from === 'gpt' && latestConversation.value) {
  const conditionalResult = await ragService.shouldUseRAGForModelResponse(
    latestConversation.value
  );

  if (conditionalResult.shouldUseRAG && conditionalResult.uncertaintyResult) {
    const ragContext = await ragService.getRAGContext(
      latestConversation.value,
      'llm_response'
    );
    
    if (ragContext) {
      storedRAGContext = ragContext;
    }
  }
}
```

## Uncertainty Detection

The system uses multiple strategies to detect when Agent's responses indicate uncertainty:

### 1. Keyword-Based Detection
Monitors for confusion indicators like "I don't understand", "I'm confused", "I'm not sure", "I need more context", "I can't determine". 

### 2. Repeated Action Detection
Tracks failed actions and triggers RAG when the same action fails multiple times consecutively on the same element. 
- Action: The type of action (click, type, navigate, etc.)
- Target: The specific element or resource the action targets (selector, URL, content, etc.)
- Pair Key: Combined as action:target (e.g., click:button.submit, type:input.email)

### 3. LLM-Based Analysis
Uses a secondary LLM to analyse main agent model's responses for uncertainty patterns when enabled. 

**Code Segment in uncertaintyDetector.ts**:
```typescript
private async detectUncertaintyWithLLM(
    text: string,
    source: 'user_input' | 'model_response',
  ): Promise<UncertaintyResult> {
    try {
      const chain = this.uncertaintyPrompt
        .pipe(this.llmUncertaintyDetector)
        .pipe(new StringOutputParser());

      const result = JSON.parse(response);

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
```
