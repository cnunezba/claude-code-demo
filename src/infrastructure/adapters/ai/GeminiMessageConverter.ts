// ABOUTME: Converts between domain messages and Gemini API format
// ABOUTME: Handles parts-based message structure and tool invocation formatting

import { Message } from '../../../domain/entities/Message';
import { ToolDefinition } from '../../../application/ports/outbound/IAIProvider';
import { Content, Part, FunctionDeclaration, SchemaType } from '@google/generative-ai';

export class GeminiMessageConverter {
  /**
   * Converts domain messages to Gemini format
   */
  toGeminiFormat(messages: readonly Message[]): Content[] {
    const geminiMessages: Content[] = [];

    for (const message of messages) {
      const role = this.mapRole(message);
      const parts = this.buildMessageParts(message);

      geminiMessages.push({
        role,
        parts
      });
    }

    return geminiMessages;
  }

  /**
   * Maps domain role to Gemini role
   */
  private mapRole(message: Message): 'user' | 'model' {
    const role = message.getRole();
    if (role.isAssistant()) return 'model';
    // Gemini doesn't have system role, map to user
    // Tool messages are handled differently in Gemini
    return 'user';
  }

  /**
   * Builds message content parts
   */
  private buildMessageParts(message: Message): Part[] {
    const parts: Part[] = [];

    // Add text content
    const content = message.getContent().getValue();
    if (content !== null && content !== undefined) {
      parts.push({
        text: content
      });
    }

    // Add tool invocations as function calls
    for (const toolInvocation of message.getToolInvocations()) {
      parts.push({
        functionCall: {
          name: toolInvocation.getToolName().getValue(),
          args: toolInvocation.getArgs()
        }
      });
    }

    // If no parts, add empty text to avoid API errors
    if (parts.length === 0) {
      parts.push({ text: '' });
    }

    return parts;
  }

  /**
   * Converts tool definitions to Gemini function declarations
   */
  toGeminiTools(tools: ToolDefinition[]): FunctionDeclaration[] {
    return tools.map(tool => ({
      name: tool.function.name,
      description: tool.function.description,
      parameters: {
        type: SchemaType.OBJECT,
        properties: tool.function.parameters.properties,
        required: tool.function.parameters.required
      }
    }));
  }
}