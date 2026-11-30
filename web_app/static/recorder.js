/**
 * In-browser PCM 16-bit WAV Audio Recorder
 * Captures microphone audio using the Web Audio API and encodes to standard WAV.
 */

class WavAudioRecorder {
    constructor() {
        this.audioContext = null;
        this.mediaStream = null;
        this.sourceNode = null;
        this.scriptNode = null;
        this.analyser = null;
        this.recordedBuffers = [];
        this.recordingLength = 0;
        this.isRecording = false;
        this.sampleRate = 44100;
    }

    async start(analyserCallback = null) {
        if (this.isRecording) return;

        // Request microphone access
        this.mediaStream = await navigator.mediaDevices.getUserMedia({
            audio: {
                echoCancellation: false,
                noiseSuppression: false,
                autoGainControl: false,
            }
        });

        // Initialize AudioContext
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        this.audioContext = new AudioCtx();
        this.sampleRate = this.audioContext.sampleRate;

        this.sourceNode = this.audioContext.createMediaStreamSource(this.mediaStream);

        // Analyser for real-time visualization
        this.analyser = this.audioContext.createAnalyser();
        this.analyser.fftSize = 256;
        this.sourceNode.connect(this.analyser);

        // ScriptProcessorNode for raw PCM capture (buffer size 4096)
        this.scriptNode = this.audioContext.createScriptProcessor(4096, 1, 1);
        this.recordedBuffers = [];
        this.recordingLength = 0;

        this.scriptNode.onaudioprocess = (e) => {
            if (!this.isRecording) return;
            const inputChannel = e.inputBuffer.getChannelData(0);
            this.recordedBuffers.push(new Float32Array(inputChannel));
            this.recordingLength += inputChannel.length;
        };

        this.sourceNode.connect(this.scriptNode);
        this.scriptNode.connect(this.audioContext.destination);

        this.isRecording = true;
    }

    async stop() {
        if (!this.isRecording) return null;
        this.isRecording = false;

        // Stop media stream tracks
        if (this.mediaStream) {
            this.mediaStream.getTracks().forEach(track => track.stop());
        }

        // Disconnect nodes
        if (this.sourceNode) this.sourceNode.disconnect();
        if (this.scriptNode) this.scriptNode.disconnect();
        if (this.audioContext && this.audioContext.state !== 'closed') {
            await this.audioContext.close();
        }

        // Merge recorded buffer chunks
        const mergedBuffer = new Float32Array(this.recordingLength);
        let offset = 0;
        for (const chunk of this.recordedBuffers) {
            mergedBuffer.set(chunk, offset);
            offset += chunk.length;
        }

        // Encode to 16-bit PCM WAV Blob
        const wavBlob = this.encodeWAV(mergedBuffer, this.sampleRate);
        return wavBlob;
    }

    encodeWAV(samples, sampleRate) {
        const buffer = new ArrayBuffer(44 + samples.length * 2);
        const view = new DataView(buffer);

        // RIFF chunk descriptor
        this.writeString(view, 0, 'RIFF');
        view.setUint32(4, 36 + samples.length * 2, true);
        this.writeString(view, 8, 'WAVE');

        // "fmt " sub-chunk
        this.writeString(view, 12, 'fmt ');
        view.setUint32(16, 16, true);          // SubChunk1Size (16 for PCM)
        view.setUint16(20, 1, true);           // AudioFormat (1 for PCM)
        view.setUint16(22, 1, true);           // NumChannels (1 = Mono)
        view.setUint32(24, sampleRate, true);  // SampleRate
        view.setUint32(28, sampleRate * 2, true); // ByteRate (SampleRate * NumChannels * BitsPerSample/8)
        view.setUint16(32, 2, true);           // BlockAlign (NumChannels * BitsPerSample/8)
        view.setUint16(34, 16, true);          // BitsPerSample (16 bits)

        // "data" sub-chunk
        this.writeString(view, 36, 'data');
        view.setUint32(40, samples.length * 2, true);

        // Write 16-bit PCM samples
        let offset = 44;
        for (let i = 0; i < samples.length; i++, offset += 2) {
            // Clamp sample to [-1.0, 1.0]
            const s = Math.max(-1, Math.min(1, samples[i]));
            // Convert to 16-bit integer
            view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
        }

        return new Blob([view], { type: 'audio/wav' });
    }

    writeString(view, offset, string) {
        for (let i = 0; i < string.length; i++) {
            view.setUint8(offset + i, string.charCodeAt(i));
        }
    }
}
