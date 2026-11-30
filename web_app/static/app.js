// Main Web Studio Controller

document.addEventListener('DOMContentLoaded', () => {
    const recorder = new WavAudioRecorder();

    // DOM Elements
    const micBtn = document.getElementById('micBtn');
    const micIcon = document.getElementById('micIcon');
    const recTimer = document.getElementById('recTimer');
    const recStatus = document.getElementById('recStatus');
    const canvas = document.getElementById('visualizerCanvas');
    const canvasCtx = canvas.getContext('2d');

    const fileInput = document.getElementById('fileInput');
    const uploadBtn = document.getElementById('uploadBtn');
    const sampleBtn = document.getElementById('sampleBtn');

    const synthWave = document.getElementById('synthWave');
    const octaveShift = document.getElementById('octaveShift');
    const pitchRange = document.getElementById('pitchRange');
    const silenceTrim = document.getElementById('silenceTrim');

    const regenBar = document.getElementById('regenBar');
    const regenInlineBtn = document.getElementById('regenInlineBtn');
    const regenCardBtn = document.getElementById('regenCardBtn');

    let currentSessionId = null;

    const spinnerBox = document.getElementById('spinnerBox');
    const spinnerText = document.getElementById('spinnerText');
    const resultsCard = document.getElementById('resultsCard');

    const audioOrig = document.getElementById('audioOrig');
    const audioSynth = document.getElementById('audioSynth');
    const syncPlayBtn = document.getElementById('syncPlayBtn');

    const metricPitch = document.getElementById('metricPitch');
    const metricNotes = document.getElementById('metricNotes');
    const metricVoicing = document.getElementById('metricVoicing');
    const metricFrames = document.getElementById('metricFrames');
    const metricDuration = document.getElementById('metricDuration');
    const metricOrigDur = document.getElementById('metricOrigDur');

    const plotImg = document.getElementById('plotImg');
    const downloadSynthWav = document.getElementById('downloadSynthWav');
    const downloadCleanWav = document.getElementById('downloadCleanWav');
    const downloadCsv = document.getElementById('downloadCsv');
    const downloadJson = document.getElementById('downloadJson');
    const downloadPlot = document.getElementById('downloadPlot');

    let timerInterval = null;
    let recordingStartTime = 0;
    let animationFrameId = null;
    let isBothPlaying = false;

    // -------------------------------------------------------------
    // Microphone Recording Handler
    // -------------------------------------------------------------
    micBtn.addEventListener('click', async () => {
        if (!recorder.isRecording) {
            try {
                await recorder.start();
                micBtn.classList.add('recording');
                micIcon.textContent = '⏹️';
                recStatus.textContent = 'Recording in progress... Hum or sing your melody!';
                recStatus.style.color = '#ef4444';

                // Start timer
                recordingStartTime = Date.now();
                updateTimer();
                timerInterval = setInterval(updateTimer, 200);

                // Start visualizer animation
                drawLiveVisualizer();
            } catch (err) {
                console.error(err);
                alert('Could not access microphone: ' + err.message + '\nPlease grant microphone permission.');
            }
        } else {
            // Stop recording
            clearInterval(timerInterval);
            cancelAnimationFrame(animationFrameId);
            clearCanvas();

            micBtn.classList.remove('recording');
            micIcon.textContent = '🎤';
            recStatus.textContent = 'Processing recording...';
            recStatus.style.color = '#94a3b8';

            const wavBlob = await recorder.stop();
            if (wavBlob && wavBlob.size > 2000) {
                await processAudioBlob(wavBlob, 'my_recording.wav');
            } else {
                alert('Recording was too short. Please record at least 1-2 seconds of humming.');
                recStatus.textContent = 'Click microphone to record again';
            }
        }
    });

    function updateTimer() {
        const elapsedMs = Date.now() - recordingStartTime;
        const totalSec = Math.floor(elapsedMs / 1000);
        const mins = String(Math.floor(totalSec / 60)).padStart(2, '0');
        const secs = String(totalSec % 60).padStart(2, '0');
        recTimer.textContent = `${mins}:${secs}`;
    }

    // -------------------------------------------------------------
    // Live Canvas Audio Visualizer
    // -------------------------------------------------------------
    function drawLiveVisualizer() {
        if (!recorder.isRecording || !recorder.analyser) return;

        const bufferLength = recorder.analyser.frequencyBinCount;
        const dataArray = new Uint8Array(bufferLength);
        recorder.analyser.getByteTimeDomainData(dataArray);

        canvasCtx.fillStyle = 'rgba(15, 17, 26, 0.4)';
        canvasCtx.fillRect(0, 0, canvas.width, canvas.height);

        canvasCtx.lineWidth = 2.5;
        canvasCtx.strokeStyle = '#06b6d4';
        canvasCtx.beginPath();

        const sliceWidth = canvas.width * 1.0 / bufferLength;
        let x = 0;

        for (let i = 0; i < bufferLength; i++) {
            const v = dataArray[i] / 128.0;
            const y = v * (canvas.height / 2);

            if (i === 0) {
                canvasCtx.moveTo(x, y);
            } else {
                canvasCtx.lineTo(x, y);
            }
            x += sliceWidth;
        }

        canvasCtx.lineTo(canvas.width, canvas.height / 2);
        canvasCtx.stroke();

        animationFrameId = requestAnimationFrame(drawLiveVisualizer);
    }

    function clearCanvas() {
        canvasCtx.fillStyle = '#0f111a';
        canvasCtx.fillRect(0, 0, canvas.width, canvas.height);
    }
    clearCanvas();

    // -------------------------------------------------------------
    // File Upload Handler
    // -------------------------------------------------------------
    uploadBtn.addEventListener('click', () => fileInput.click());

    fileInput.addEventListener('change', async (e) => {
        const file = e.target.files[0];
        if (!file) return;

        recStatus.textContent = `Processing file: ${file.name}...`;
        await processAudioBlob(file, file.name);
        fileInput.value = '';
    });

    // -------------------------------------------------------------
    // Sample Audio Handler
    // -------------------------------------------------------------
    sampleBtn.addEventListener('click', async () => {
        showLoading('Loading synthetic humming sample (C4 to A4) and extracting features...');
        try {
            const wave = synthWave.value;
            const shift = octaveShift ? octaveShift.value : 0;
            const res = await fetch(`/api/sample?synth_wave=${wave}&octave_shift=${shift}`, { method: 'POST' });
            if (!res.ok) throw new Error('Failed to analyze sample');
            const data = await res.json();
            displayResults(data);
        } catch (err) {
            console.error(err);
            alert('Error running sample analysis: ' + err.message);
        } finally {
            hideLoading();
        }
    });

    // -------------------------------------------------------------
    // Audio Processing API Call
    // -------------------------------------------------------------
    async function processAudioBlob(blob, filename) {
        showLoading('Uploading audio and running pYIN pitch extraction pipeline...');

        const reader = new FileReader();
        reader.onloadend = async () => {
            const base64Data = reader.result;

            // Pitch range options
            let fmin = 65.0, fmax = 1100.0;
            if (pitchRange.value === 'male') {
                fmin = 65.0; fmax = 500.0;
            } else if (pitchRange.value === 'female') {
                fmin = 130.0; fmax = 1100.0;
            }

            const payload = {
                audio_base64: base64Data,
                filename: filename,
                synth_wave: synthWave.value,
                octave_shift: parseInt(octaveShift ? octaveShift.value : '0', 10),
                fmin: fmin,
                fmax: fmax,
                top_db: parseFloat(silenceTrim.value),
            };

            try {
                const response = await fetch('/api/analyze', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload),
                });

                if (!response.ok) {
                    const err = await response.json();
                    throw new Error(err.detail || 'Server analysis error');
                }

                const data = await response.json();
                displayResults(data);
            } catch (err) {
                console.error(err);
                alert('Analysis failed: ' + err.message);
            } finally {
                hideLoading();
            }
        };

        reader.readAsDataURL(blob);
    }

    // -------------------------------------------------------------
    // Render Results
    // -------------------------------------------------------------
    function displayResults(data) {
        const m = data.metrics;
        const u = data.urls;

        // Metrics
        metricPitch.textContent = `${m.min_pitch_hz} - ${m.max_pitch_hz} Hz`;
        metricNotes.textContent = `Notes: ${m.lowest_note} to ${m.highest_note}`;

        metricVoicing.textContent = `${m.voiced_percentage}%`;
        metricFrames.textContent = `${m.voiced_frames} of ${m.total_frames} frames`;

        metricDuration.textContent = `${m.duration_sec} s`;
        metricOrigDur.textContent = `Trimmed from ${m.original_duration_sec} s`;

        // Audio Players
        audioOrig.src = u.preprocessed_audio + `?t=${Date.now()}`;
        audioSynth.src = u.synth_audio + `?t=${Date.now()}`;

        // Plot
        plotImg.src = u.plot_image + `?t=${Date.now()}`;

        // Download Links
        downloadSynthWav.href = u.synth_audio;
        downloadSynthWav.download = `${data.session_id}_verification_synth.wav`;

        downloadCleanWav.href = u.preprocessed_audio;
        downloadCleanWav.download = `${data.session_id}_preprocessed_16k.wav`;

        downloadCsv.href = u.features_csv;
        downloadCsv.download = `${data.session_id}_features.csv`;

        downloadJson.href = u.features_json;
        downloadJson.download = `${data.session_id}_features.json`;

        downloadPlot.href = u.plot_image;
        downloadPlot.download = `${data.session_id}_plot.png`;

        // Save current session for instant re-generation
        currentSessionId = data.session_id;
        if (regenBar) regenBar.style.display = 'flex';

        // Show Results Card
        resultsCard.style.display = 'flex';
        resultsCard.scrollIntoView({ behavior: 'smooth' });
    }

    // -------------------------------------------------------------
    // Re-Generate on Same Audio Handler
    // -------------------------------------------------------------
    async function handleRegenerate() {
        if (!currentSessionId) {
            alert('Please record or load an audio sample first before re-generating.');
            return;
        }

        const waveName = synthWave.options[synthWave.selectedIndex].text;
        const shiftText = octaveShift.options[octaveShift.selectedIndex].text;
        showLoading(`Re-synthesizing on same audio: ${waveName} (${shiftText})...`);

        let fmin = 65.0, fmax = 1100.0;
        if (pitchRange.value === 'male') {
            fmin = 65.0; fmax = 500.0;
        } else if (pitchRange.value === 'female') {
            fmin = 130.0; fmax = 1100.0;
        }

        const payload = {
            session_id: currentSessionId,
            synth_wave: synthWave.value,
            octave_shift: parseInt(octaveShift ? octaveShift.value : '0', 10),
            fmin: fmin,
            fmax: fmax,
            top_db: parseFloat(silenceTrim.value),
        };

        try {
            const response = await fetch('/api/regenerate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
            });

            if (!response.ok) {
                const err = await response.json();
                throw new Error(err.detail || 'Re-generation error');
            }

            const data = await response.json();
            displayResults(data);
        } catch (err) {
            console.error(err);
            alert('Re-generation failed: ' + err.message);
        } finally {
            hideLoading();
        }
    }

    if (regenInlineBtn) regenInlineBtn.addEventListener('click', handleRegenerate);
    if (regenCardBtn) regenCardBtn.addEventListener('click', handleRegenerate);

    // Visual pulse effect when options change
    function onOptionChanged() {
        if (currentSessionId && regenBar) {
            regenBar.style.display = 'flex';
            if (regenInlineBtn) regenInlineBtn.style.boxShadow = '0 0 15px #ec4899';
            if (regenCardBtn) regenCardBtn.style.boxShadow = '0 0 15px #ec4899';
            setTimeout(() => {
                if (regenInlineBtn) regenInlineBtn.style.boxShadow = 'none';
                if (regenCardBtn) regenCardBtn.style.boxShadow = 'none';
            }, 1200);
        }
    }

    synthWave.addEventListener('change', onOptionChanged);
    octaveShift.addEventListener('change', onOptionChanged);
    pitchRange.addEventListener('change', onOptionChanged);
    silenceTrim.addEventListener('change', onOptionChanged);

    // -------------------------------------------------------------
    // Synchronized Audio Playback
    // -------------------------------------------------------------
    syncPlayBtn.addEventListener('click', () => {
        if (!isBothPlaying) {
            audioOrig.currentTime = 0;
            audioSynth.currentTime = 0;
            audioOrig.play();
            audioSynth.play();
            syncPlayBtn.innerHTML = '<span>⏸️</span> Pause Both';
            isBothPlaying = true;
        } else {
            audioOrig.pause();
            audioSynth.pause();
            syncPlayBtn.innerHTML = '<span>▶️</span> Play Both Synchronized (By-Ear Comparison)';
            isBothPlaying = false;
        }
    });

    audioOrig.addEventListener('ended', () => {
        isBothPlaying = false;
        syncPlayBtn.innerHTML = '<span>▶️</span> Play Both Synchronized (By-Ear Comparison)';
    });

    function showLoading(msg) {
        spinnerText.textContent = msg || 'Processing audio...';
        spinnerBox.style.display = 'flex';
        resultsCard.style.display = 'none';
        spinnerBox.scrollIntoView({ behavior: 'smooth' });
    }

    function hideLoading() {
        spinnerBox.style.display = 'none';
    }
});
