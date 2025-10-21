// ABOUTME: Unit tests for GeminiAdapter with comprehensive IAIProvider interface compliance
// ABOUTME: Tests streaming completion, tool calling, error handling, and connection validation

import { describe, it, expect, beforeEach, vi } from 'vitest';
import { GeminiAdapter } from '../GeminiAdapter';
import { Message } from '../../../../domain/entities/Message';
import { MessageRole } from '../../../../domain/value-objects/MessageRole';
import { MessageContent } from '../../../../domain/value-objects/MessageContent';
import { AICompletionRequest, ToolDefinition } from '../../../../application/ports/outbound/IAIProvider';

// Mock the Google Generative AI SDK
const mockStreamResponse = {
  stream: async function* () {
    yield {
      candidates: [
        {
          content: {
            parts: [{ text: 'Hello, I am Gemini!' }]
          }
        }
      ]
    };
  }
};

const mockModel = {
  startChat: vi.fn().mockReturnValue({
    sendMessageStream: vi.fn().mockResolvedValue(mockStreamResponse)
  }),
  generateContent: vi.fn()
};

const mockGoogleGenerativeAI = {
  getGenerativeModel: vi.fn().mockReturnValue(mockModel)
};

vi.mock('@google/generative-ai', () => ({
  GoogleGenerativeAI: vi.fn().mockImplementation(() => mockGoogleGenerativeAI),
  SchemaType: {
    OBJECT: 'object',
    STRING: 'string',
    NUMBER: 'number',
    BOOLEAN: 'boolean',
    ARRAY: 'array'
  }
}));

describe('GeminiAdapter', () => {
  let adapter: GeminiAdapter;
  const testApiKey = 'test-gemini-api-key';

  beforeEach(() => {
    vi.clearAllMocks();
    adapter = new GeminiAdapter(testApiKey);
  });

  describe('constructor', () => {
    it('should initialize with API key', () => {
      expect(adapter).toBeInstanceOf(GeminiAdapter);
      expect(adapter.getProviderName()).toBe('Google Gemini');
    });

    it('should throw error for missing API key', () => {
      expect(() => new GeminiAdapter('')).toThrow('Gemini API key is required');
    });
  });

  describe('streamCompletion', () => {
    const createBasicRequest = (): AICompletionRequest => ({
      messages: [
        Message.create(
          MessageRole.user(),
          MessageContent.from('Hello, how are you?')
        )
      ],
      tools: [],
      model: 'gemini-2.0-flash-exp',
      temperature: 0.7,
      maxTokens: 1000
    });

    it('should stream text completion successfully', async () => {
      const request = createBasicRequest();
      const chunks = [];

      for await (const chunk of adapter.streamCompletion(request)) {
        chunks.push(chunk);
      }

      expect(chunks).toHaveLength(1);
      expect(chunks[0]).toEqual({
        type: 'text',
        content: 'Hello, I am Gemini!'
      });
    });

    it('should handle multiple messages in conversation', async () => {
      const request: AICompletionRequest = {
        messages: [
          Message.create(
            MessageRole.system(),
            MessageContent.from('You are a helpful assistant.')
          ),
          Message.create(
            MessageRole.user(),
            MessageContent.from('What is 2+2?')
          )
        ],
        tools: [],
        model: 'gemini-2.0-flash-exp'
      };

      const chunks = [];
      for await (const chunk of adapter.streamCompletion(request)) {
        chunks.push(chunk);
      }

      expect(mockModel.startChat).toHaveBeenCalledWith({
        history: [
          {
            role: 'user',
            parts: [{ text: 'You are a helpful assistant.' }]
          }
        ]
      });
    });

    it('should handle tool calling request', async () => {
      const toolDefinition: ToolDefinition = {
        type: 'function',
        function: {
          name: 'get_weather',
          description: 'Get current weather for a location',
          parameters: {
            type: 'object',
            properties: {
              location: {
                type: 'string',
                description: 'The city and state'
              }
            },
            required: ['location']
          }
        }
      };

      const request: AICompletionRequest = {
        ...createBasicRequest(),
        tools: [toolDefinition]
      };

      // Mock tool calling response
      const mockToolResponse = {
        stream: async function* () {
          yield {
            candidates: [
              {
                content: {
                  parts: [
                    {
                      functionCall: {
                        name: 'get_weather',
                        args: { location: 'New York' }
                      }
                    }
                  ]
                }
              }
            ]
          };
        }
      };

      mockModel.startChat().sendMessageStream.mockResolvedValue(mockToolResponse);

      const chunks = [];
      for await (const chunk of adapter.streamCompletion(request)) {
        chunks.push(chunk);
      }

      expect(chunks).toHaveLength(1);
      expect(chunks[0].type).toBe('tool_call');
      expect(chunks[0].toolCall?.name).toBe('get_weather');
      expect(chunks[0].toolCall?.arguments).toEqual({ location: 'New York' });
    });

    it('should handle streaming errors gracefully', async () => {
      const request = createBasicRequest();
      
      const mockErrorResponse = {
        stream: async function* () {
          throw new Error('API rate limit exceeded');
        }
      };

      mockModel.startChat().sendMessageStream.mockResolvedValue(mockErrorResponse);

      const chunks = [];
      for await (const chunk of adapter.streamCompletion(request)) {
        chunks.push(chunk);
      }

      expect(chunks).toHaveLength(1);
      expect(chunks[0].type).toBe('error');
      expect(chunks[0].error).toContain('API rate limit exceeded');
    });

    it('should handle empty messages gracefully', async () => {
      const request: AICompletionRequest = {
        messages: [],
        tools: [],
        model: 'gemini-2.0-flash-exp'
      };

      const chunks = [];
      for await (const chunk of adapter.streamCompletion(request)) {
        chunks.push(chunk);
      }

      expect(chunks).toHaveLength(1);
      expect(chunks[0].type).toBe('error');
      expect(chunks[0].error).toBe('No messages provided');
    });
  });

  describe('getAvailableModels', () => {
    it('should return list of supported Gemini models', async () => {
      const models = await adapter.getAvailableModels();
      
      expect(models).toContain('gemini-2.0-flash-exp');
      expect(models).toContain('gemini-1.5-flash');
      expect(models).toContain('gemini-1.5-pro');
      expect(models.length).toBeGreaterThan(0);
    });
  });

  describe('validateConnection', () => {
    it('should validate connection successfully with valid API key', async () => {
      // Mock successful validation
      mockModel.generateContent.mockResolvedValue({
        response: {
          text: () => 'Test response'
        }
      });

      const isValid = await adapter.validateConnection();
      expect(isValid).toBe(true);
    });

    it('should fail validation with invalid API key', async () => {
      // Mock authentication error
      mockModel.generateContent.mockRejectedValue(
        new Error('API key not valid')
      );

      const isValid = await adapter.validateConnection();
      expect(isValid).toBe(false);
    });

    it('should fail validation on network error', async () => {
      // Mock network error
      mockModel.generateContent.mockRejectedValue(
        new Error('Network error')
      );

      const isValid = await adapter.validateConnection();
      expect(isValid).toBe(false);
    });
  });

  describe('getProviderName', () => {
    it('should return correct provider name', () => {
      expect(adapter.getProviderName()).toBe('Google Gemini');
    });
  });

  describe('error handling', () => {
    it('should map Gemini API errors to appropriate error messages', async () => {
      const request: AICompletionRequest = {
        messages: [
          Message.create(
            MessageRole.user(),
            MessageContent.from('Test message')
          )
        ],
        tools: [],
        model: 'gemini-2.0-flash-exp'
      };
      
      // Mock specific API error types
      const testCases = [
        { error: 'PERMISSION_DENIED', expectedMessage: 'Authentication failed' },
        { error: 'RESOURCE_EXHAUSTED', expectedMessage: 'Rate limit exceeded' },
        { error: 'INVALID_ARGUMENT', expectedMessage: 'Invalid request' },
        { error: 'UNKNOWN_ERROR', expectedMessage: 'UNKNOWN_ERROR' }
      ];

      for (const testCase of testCases) {
        const mockErrorResponse = {
          stream: async function* () {
            throw new Error(testCase.error);
          }
        };

        mockModel.startChat().sendMessageStream.mockResolvedValue(mockErrorResponse);

        const chunks = [];
        for await (const chunk of adapter.streamCompletion(request)) {
          chunks.push(chunk);
        }

        expect(chunks[0].type).toBe('error');
        expect(chunks[0].error).toContain(testCase.expectedMessage);
      }
    });
  });
});