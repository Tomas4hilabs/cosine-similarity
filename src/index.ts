import { pipeline } from '@xenova/transformers';
import pkg from 'ml-distance/lib/similarities.js';
const { cosine } = pkg;

function reshape(data: Float32Array, dims: number[]): number[][] {
    const [batch, tokens, dim] = dims;
    const result: number[][] = [];

    for (let i = 0; i < tokens; i++) {
        const start = i * dim;
        const end = start + dim;
        result.push(Array.from(data.slice(start, end)));
    }

    return result;
}

function meanPooling(embeddings: number[][]): number[] {
    const length = embeddings.length;
    const dimension = embeddings[0].length;
    const mean = new Array(dimension).fill(0);

    for (let i = 0; i < length; i++) {
        for (let j = 0; j < dimension; j++) {
            mean[j] += embeddings[i][j];
        }
    }

    return mean.map(val => val / length);
}

const embedder = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2');

const sentence1 = await embedder('The quick brown fox jumps over the lazy dog');
const sentence2 = await embedder('The speedy brown fox');

const embedding1 = meanPooling(reshape(sentence1.data as Float32Array, sentence1.dims));
const embedding2 = meanPooling(reshape(sentence2.data as Float32Array, sentence2.dims));

const similarity = cosine(embedding1, embedding2);

console.log('Cosine Similarity:', similarity); 



