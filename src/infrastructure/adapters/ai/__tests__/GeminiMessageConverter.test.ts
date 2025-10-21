// ABOUTME: Unit tests for GeminiMessageConverter with domain message mapping
// ABOUTME: Tests domain Message to Gemini format conversion and tool calling compatibility

import { describe, it, expect, beforeEach } from 'vitest';
import { GeminiMessageConverter } from '../GeminiMessageConverter';
import { Message } from '../../../../domain/entities/Message';
import { MessageRole } from '../../../../domain/value-objects/MessageRole';
import { MessageContent } from '../../../../domain/value-objects/MessageContent';
import { ToolInvocation } from '../../../../domain/entities/ToolInvocation';
import { ToolName } from '../../../../domain/value-objects/ToolName';
import { ToolDefinition } from '../../../../application/ports/outbound/IAIProvider';

describe('GeminiMessageConverter', () => {
  let converter: GeminiMessageConverter;

  beforeEach(() => {
    converter = new GeminiMessageConverter();
  });

  describe('toGeminiFormat', () => {
    it('should convert simple user message to Gemini format', () => {
      // Given
      const message = Message.create(
        MessageRole.user(),
        MessageContent.from('Hello, how are you?')
      );
      const messages = [message];

      // When
      const result = converter.toGeminiFormat(messages);

      // Then
      expect(result).toEqual([
        {
          role: 'user',
          parts: [{ text: 'Hello, how are you?' }]
        }
      ]);
    });

    it('should convert assistant message to Gemini format', () => {
      // Given
      const message = Message.create(
        MessageRole.assistant(),
        MessageContent.from('I am doing well, thank you!')
      );
      const messages = [message];

      // When
      const result = converter.toGeminiFormat(messages);

      // Then
      expect(result).toEqual([
        {
          role: 'model',
          parts: [{ text: 'I am doing well, thank you!' }]
        }
      ]);
    });

    it('should convert system message to Gemini format', () => {
      // Given
      const message = Message.create(
        MessageRole.system(),
        MessageContent.from('You are a helpful assistant.')
      );
      const messages = [message];

      // When
      const result = converter.toGeminiFormat(messages);

      // Then
      expect(result).toEqual([
        {
          role: 'user',
          parts: [{ text: 'You are a helpful assistant.' }]
        }
      ]);
    });

    it('should handle empty content message', () => {
      // Given
      const message = Message.create(
        MessageRole.user(),
        MessageContent.empty()
      );
      const messages = [message];

      // When
      const result = converter.toGeminiFormat(messages);

      // Then
      expect(result).toEqual([
        {
          role: 'user',
          parts: [{ text: '' }]
        }
      ]);
    });
  });

  describe('toGeminiTools', () => {
    it('should convert tool definitions to Gemini function declarations', () => {
      // Given
      const tools: ToolDefinition[] = [
        {
          type: 'function',
          function: {
            name: 'get_weather',
            description: 'Get current weather for a location',
            parameters: {
              type: 'object',
              properties: {
                location: {
                  type: 'string',
                  description: 'City name'
                }
              },
              required: ['location']
            }
          }
        }
      ];

      // When
      const result = converter.toGeminiTools(tools);

      // Then
      expect(result).toEqual([
        {
          name: 'get_weather',
          description: 'Get current weather for a location',
          parameters: {
            type: 'object',
            properties: {
              location: {
                type: 'string',
                description: 'City name'
              }
            },
            required: ['location']
          }
        }
      ]);
    });

    it('should handle empty tools array', () => {
      // Given
      const tools: ToolDefinition[] = [];

      // When
      const result = converter.toGeminiTools(tools);

      // Then
      expect(result).toEqual([]);
    });
  });

  describe('edge cases', () => {
    it('should handle empty messages array', () => {
      // Given
      const messages: Message[] = [];

      // When
      const result = converter.toGeminiFormat(messages);

      // Then
      expect(result).toEqual([]);
    });

    it('should handle very long message content', () => {
      // Given
      const longContent = 'A'.repeat(10000);
      const message = Message.create(
        MessageRole.user(),
        MessageContent.from(longContent)
      );
      const messages = [message];

      // When
      const result = converter.toGeminiFormat(messages);

      // Then
      expect(result).toEqual([
        {
          role: 'user',
          parts: [{ text: longContent }]
        }
      ]);
    });
  });
});