const express = require('express');
const cors = require('cors');
const path = require('path');
const { spawn } = require('child_process');

const app = express();
const PORT = process.env.PORT || 3000;
const PYTHON_BIN = process.env.PYTHON_BIN || 'python3';
const ONNX_MODEL = process.env.ONNX_MODEL || path.join(__dirname, 'rfdetr-small.onnx');

app.use(cors());
app.use(express.json({ limit: '25mb' }));
app.use(express.static(path.join(__dirname, 'public')));

const CLASSES = ["Center", "Gauge", "Max", "Min", "Pointer", "Background"];

function sigmoid(x) {
    return 1 / (1 + Math.exp(-x));
}

function calculateGaugeValue(pts, minVal = 0, maxVal = 100) {
    const { Center: c, Min: mn, Max: mx, Pointer: p } = pts;
    if (!c || !mn || !mx || !p) return null;

    const angle = (pt) => {
        let deg = (Math.atan2(pt.y - c.y, pt.x - c.x) * 180) / Math.PI;
        return (deg + 360) % 360;
    };

    const aMin = angle(mn);
    const aMax = angle(mx);
    const aPtr = angle(p);

    const totalSweep = (aMax - aMin + 360) % 360 || 360;
    const ptrSweep = (aPtr - aMin + 360) % 360;
    const ratio = Math.max(0, Math.min(1, ptrSweep / totalSweep));
    const value = minVal + ratio * (maxVal - minVal);

    return {
        value: Number(value.toFixed(2)),
        ratio: Number(ratio.toFixed(4)),
        angles: {
            min: aMin.toFixed(1),
            max: aMax.toFixed(1),
            pointer: aPtr.toFixed(1),
            totalSweep: totalSweep.toFixed(1)
        }
    };
}

// Endpoint: Health Check
app.get('/api/health', (req, res) => {
    res.json({ status: 'ok', model: ONNX_MODEL });
});

// Endpoint: RF-DETR Analog Gauge Detection
app.post('/api/infer', (req, res) => {
    const { tensorBase64, minVal = 0, maxVal = 100, confThreshold = 0.35 } = req.body;
    if (!tensorBase64) return res.status(400).json({ error: 'Missing tensorBase64' });

    const inputBuffer = Buffer.from(tensorBase64, 'base64');
    const py = spawn(PYTHON_BIN, [path.join(__dirname, 'infer_onnx.py')], {
        env: { ...process.env, ONNX_MODEL }
    });

    const chunks = [];
    let errText = '';
    py.stdout.on('data', (chunk) => chunks.push(chunk));
    py.stderr.on('data', (chunk) => { errText += chunk.toString(); });

    py.on('close', (code) => {
        if (code !== 0) {
            return res.status(500).json({ error: 'ONNX inference failed', details: errText });
        }

        const outBuffer = Buffer.concat(chunks);
        const detsBytes = 300 * 4 * 4;
        const dets = new Float32Array(outBuffer.buffer, outBuffer.byteOffset, 300 * 4);
        const labels = new Float32Array(outBuffer.buffer, outBuffer.byteOffset + detsBytes, 300 * 6);

        const bestByClass = {};
        for (let i = 0; i < 300; i++) {
            let maxScore = -Infinity;
            let classId = -1;
            for (let c = 0; c < 5; c++) {
                const score = sigmoid(labels[i * 6 + c]);
                if (score > maxScore) {
                    maxScore = score;
                    classId = c;
                }
            }
            if (maxScore >= confThreshold) {
                const className = CLASSES[classId];
                if (!bestByClass[className] || maxScore > bestByClass[className].score) {
                    bestByClass[className] = {
                        className,
                        classId,
                        score: Number(maxScore.toFixed(4)),
                        cx: dets[i * 4],
                        cy: dets[i * 4 + 1],
                        w: dets[i * 4 + 2],
                        h: dets[i * 4 + 3]
                    };
                }
            }
        }

        const reading = calculateGaugeValue(
            {
                Center: bestByClass.Center,
                Min: bestByClass.Min,
                Max: bestByClass.Max,
                Pointer: bestByClass.Pointer
            },
            Number(minVal),
            Number(maxVal)
        );

        res.json({ detections: bestByClass, reading });
    });

    py.stdin.write(inputBuffer);
    py.stdin.end();
});

// Endpoint: PaddleOCR Digital Gauge Reading
app.post('/api/ocr', (req, res) => {
    const { imageBase64 } = req.body;
    if (!imageBase64) return res.status(400).json({ error: 'Missing imageBase64' });

    const base64Data = imageBase64.replace(/^data:image\/\w+;base64,/, '');
    const imgBuffer = Buffer.from(base64Data, 'base64');

    const py = spawn(PYTHON_BIN, [path.join(__dirname, 'ocr_paddle.py')]);

    let output = '';
    let errorOutput = '';
    py.stdout.on('data', (data) => { output += data.toString(); });
    py.stderr.on('data', (data) => { errorOutput += data.toString(); });

    py.on('close', (code) => {
        if (code !== 0) {
            return res.status(500).json({ error: 'PaddleOCR failed', details: errorOutput });
        }
        try {
            res.json(JSON.parse(output));
        } catch (err) {
            res.status(500).json({ error: 'Invalid JSON from PaddleOCR', raw: output });
        }
    });

    py.stdin.write(imgBuffer);
    py.stdin.end();
});

app.listen(PORT, () => {
    console.log(`GaugeVision Server running at http://localhost:${PORT}`);
});
