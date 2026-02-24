/**
 * Local embeddings via Xenova/transformers.js
 * No API calls, runs in-process
 */

// @ts-ignore - dynamic import for ESM
let transformers: any = null;
let embedder: any = null;

export async function initEmbedder(): Promise<void> {
  if (embedder) return;
  
  console.error('[sem] Loading embedding model...');
  
  // Dynamic import to avoid sharp initialization issues
  transformers = await import('@xenova/transformers');
  
  // Configure env
  transformers.env.allowRemoteModels = true;
  transformers.env.cacheDir = './.sem-cache';
  
  embedder = await transformers.pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2', {
    quantized: true,
  });
  console.error('[sem] Embedding model ready');
}

export async function embed(text: string): Promise<number[]> {
  if (!embedder) {
    await initEmbedder();
  }
  
  const output = await embedder(text, { pooling: 'mean', normalize: true });
  return Array.from(output.data);
}

export function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length !== b.length) return 0;
  
  let dot = 0;
  let normA = 0;
  let normB = 0;
  
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom === 0 ? 0 : dot / denom;
}

export function cosineDistance(a: number[], b: number[]): number {
  return 1 - cosineSimilarity(a, b);
}

// Base64 encode/decode for storage
export function encodeEmbedding(embedding: number[]): string {
  const buffer = new Float32Array(embedding);
  return Buffer.from(buffer.buffer).toString('base64');
}

export function decodeEmbedding(b64: string): number[] {
  const buffer = Buffer.from(b64, 'base64');
  const floats = new Float32Array(buffer.buffer, buffer.byteOffset, buffer.length / 4);
  return Array.from(floats);
}
