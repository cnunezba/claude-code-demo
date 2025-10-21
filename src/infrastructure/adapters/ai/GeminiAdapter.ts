// ABOUTME: Implements IAIProvider for Google Gemini models
// ABOUTME: Converts domain messages to Gemini format and streams responses

import { GoogleGenerativeAI } from '@google/generative-ai';
import { IAIProvider, AICompletionRequest, AIStreamChunk, ToolDefinition } from '../../../application/ports/outbound/IAIProvider';
import { GeminiMessageConverter } from './GeminiMessageConverter';

export class GeminiAdapter implements IAIProvider {
  private readonly client: GoogleGenerativeAI;
  private readonly messageConverter: GeminiMessageConverter;
  private readonly defaultModel: string;

  constructor(apiKey: string, model: string = 'gemini-2.5-flash') {
    if (!apiKey) {
      throw new Error('Gemini API key is required');
    }

    this.client = new GoogleGenerativeAI(apiKey);
    this.messageConverter = new GeminiMessageConverter();
    this.defaultModel = model;
  }

  async *streamCompletion(request: AICompletionRequest): AsyncIterable<AIStreamChunk> {
    try {
      // Convert messages to Gemini format
      const geminiMessages = this.messageConverter.toGeminiFormat(request.messages);
      const tools = request.tools.length > 0 
        ? this.messageConverter.toGeminiTools(request.tools) 
        : undefined;

      // Create model with tool configuration
      const model = this.client.getGenerativeModel({
        model: request.model || this.defaultModel,
        tools: tools ? [{ functionDeclarations: tools }] : undefined,
        generationConfig: {
          temperature: request.temperature,
          maxOutputTokens: request.maxTokens,
        }
      });

      // Build conversation history and latest message
      const conversationHistory = geminiMessages.slice(0, -1);
      const latestMessage = geminiMessages[geminiMessages.length - 1];

      if (!latestMessage) {
        yield {
          type: 'error',
          error: 'No messages provided'
        };
        return;
      }

      // Start chat with history
      const chat = model.startChat({
        history: conversationHistory
      });

      // Stream the response - convert Parts to string for simple case
      const messageContent = latestMessage.parts
        .map(part => part.text || '')
        .join('');
      
      const result = await chat.sendMessageStream(messageContent);

      for await (const chunk of result.stream) {
        const response = await chunk;

        for (const candidate of response.candidates || []) {
          // Handle text content
          if (candidate.content?.parts) {
            for (const part of candidate.content.parts) {
              if (part.text) {
                yield {
                  type: 'text',
                  content: part.text
                };
              }

              // Handle function calls
              if (part.functionCall) {
                yield {
                  type: 'tool_call',
                  toolCall: {
                    id: `tool_${Date.now()}_${Math.random()}`,
                    name: part.functionCall.name,
                    arguments: (part.functionCall.args || {}) as Record<string, unknown>
                  }
                };
              }
            }
          }
        }

        // Handle usage information
        if (response.usageMetadata) {
          yield {
            type: 'usage',
            usage: {
              promptTokens: response.usageMetadata.promptTokenCount || 0,
              completionTokens: response.usageMetadata.candidatesTokenCount || 0,
              totalTokens: response.usageMetadata.totalTokenCount || 0
            },
            finishReason: 'stop'
          };
        }
      }

    } catch (error) {
      const mappedError = this.mapGeminiError(error);
      yield {
        type: 'error',
        error: mappedError.message
      };
      throw mappedError;
    }
  }

  async getAvailableModels(): Promise<string[]> {
    try {
      // Gemini models are predefined
      return [
        'gemini-2.5-flash',
        'gemini-pro',
        'gemini-pro-vision'
      ];
    } catch (error) {
      console.error('Failed to fetch Gemini models:', error);
      return [this.defaultModel];
    }
  }

  async validateConnection(): Promise<boolean> {
    try {
      // Try to create a model instance as a connectivity check
      const model = this.client.getGenerativeModel({ model: this.defaultModel });
      
      // Test with a minimal request
      const result = await model.generateContent('test');
      return !!result;
    } catch (error) {
      console.error('Gemini connection validation failed:', error);
      return false;
    }
  }

  getProviderName(): string {
    return 'Gemini';
  }

  /**
   * Generates a unique tool call ID compatible with existing system
   */
  private generateToolCallId(): string {
    return `call_${Math.random().toString(36).substr(2, 9)}`;
  }

  /**
   * Maps Gemini-specific errors to consistent error format
   */
  private mapGeminiError(error: any): Error {
    const message = error?.message || 'Unknown error occurred';
    
    if (message.includes('API_KEY_INVALID') || message.includes('invalid API key')) {
      return new Error('Invalid Gemini API key');
    }
    
    if (message.includes('QUOTA_EXCEEDED') || message.includes('quota')) {
      return new Error('Gemini API quota exceeded');
    }
    
    if (message.includes('MODEL_NOT_FOUND') || message.includes('model not found')) {
      return new Error(`Gemini model not found: ${this.defaultModel}`);
    }
    
    if (message.includes('CONTENT_FILTERED') || message.includes('content filtered')) {
      return new Error('Content filtered by Gemini');
    }
    
    return new Error(`Gemini API error: ${message}`);
  }
}