FROM node:20-slim

# ติดตั้ง Python และไลบรารีระบบที่จำเป็นสำหรับ OpenCV / PaddleOCR
RUN apt-get update && apt-get install -y \
    python3 python3-pip libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ติดตั้ง Node dependencies
COPY package.json ./
RUN npm install --production

# ติดตั้ง Python dependencies
COPY requirements.txt ./
RUN pip3 install --no-cache-dir --break-system-packages -r requirements.txt

# คัดลอกไฟล์โค้ดและโมเดล
COPY . .

ENV PORT=3000
ENV ONNX_MODEL=/app/rfdetr-small.onnx
EXPOSE 3000

CMD ["npm", "start"]
