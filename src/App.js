import React, { useState, useRef, useEffect } from 'react';
import * as tf from '@tensorflow/tfjs';
import '@tensorflow/tfjs-backend-webgl';
import * as faceLandmarksDetection from '@tensorflow-models/face-landmarks-detection';

function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const [isTracking, setIsTracking] = useState(false);
  const [gazePosition, setGazePosition] = useState({ x: 0, y: 0 });
  const [blinkCount, setBlinkCount] = useState(0);
  const [isBlinking, setIsBlinking] = useState(false);
  const [clickTargets, setClickTargets] = useState([
    { id: 1, x: 20, y: 20, clicked: false },
    { id: 2, x: 50, y: 20, clicked: false },
    { id: 3, x: 80, y: 20, clicked: false },
    { id: 4, x: 20, y: 50, clicked: false },
    { id: 5, x: 50, y: 50, clicked: false },
    { id: 6, x: 80, y: 50, clicked: false },
  ]);
  const [focusedTarget, setFocusedTarget] = useState(null);
  const [calibrationMode, setCalibrationMode] = useState(false);
  const [calibrationPoints, setCalibrationPoints] = useState([]);
  const [currentCalibrationIndex, setCurrentCalibrationIndex] = useState(0);
  const [isCalibrating, setIsCalibrating] = useState(false);
  
  const detectorRef = useRef(null);
  const blinkTimerRef = useRef(null);
  const focusTimerRef = useRef(null);
  const calibrationDataRef = useRef([]);
  const animationFrameRef = useRef(null);
  const latestGazeRef = useRef(null);
  const latestGazeTsRef = useRef(0);
  const isTrackingRef = useRef(false);
  const calibrationBoundsRef = useRef(null);
  const smoothedGazeRef = useRef({ x: 50, y: 50 });
  const detectIntervalRef = useRef(null);
  const isEstimatingRef = useRef(false);
  const lastStableGazeRef = useRef({ x: 50, y: 50 });
  const lastBlinkTsRef = useRef(0);

  useEffect(() => {
    return () => {
      isTrackingRef.current = false;
      if (blinkTimerRef.current) clearTimeout(blinkTimerRef.current);
      if (focusTimerRef.current) clearTimeout(focusTimerRef.current);
      if (animationFrameRef.current) cancelAnimationFrame(animationFrameRef.current);
      if (detectIntervalRef.current) clearInterval(detectIntervalRef.current);
    };
  }, []);

  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 }
      });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
        await new Promise(resolve => {
          if (!videoRef.current) return resolve();
          if (videoRef.current.readyState >= 2 && videoRef.current.videoWidth > 0) {
            return resolve();
          }
          const onReady = () => {
            videoRef.current?.removeEventListener('loadedmetadata', onReady);
            videoRef.current?.removeEventListener('canplay', onReady);
            resolve();
          };
          videoRef.current.addEventListener('loadedmetadata', onReady, { once: true });
          videoRef.current.addEventListener('canplay', onReady, { once: true });
        });
      }
      return true;
    } catch (err) {
      console.error('カメラアクセスエラー:', err);
      alert('カメラへのアクセスが拒否されました');
      return false;
    }
  };

  const loadFaceMesh = async () => {
    try {
      const model = faceLandmarksDetection.SupportedModels.MediaPipeFaceMesh;
      const detectorConfig = {
        runtime: 'mediapipe',
        maxFaces: 1,
        refineLandmarks: true,
        solutionPath: 'https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh'
      };
      
      const detector = await faceLandmarksDetection.createDetector(model, detectorConfig);
      detectorRef.current = detector;
      console.log('FaceMesh loaded successfully');
      return true;
    } catch (err) {
      console.error('FaceMeshの読み込みエラー:', err);
      alert('モデルの読み込みに失敗しました: ' + err.message);
      return false;
    }
  };

  const calculateEyeAspectRatio = (eye) => {
    const vertical1 = Math.hypot(
      eye[1][0] - eye[5][0],
      eye[1][1] - eye[5][1]
    );
    const vertical2 = Math.hypot(
      eye[2][0] - eye[4][0],
      eye[2][1] - eye[4][1]
    );
    const horizontal = Math.hypot(
      eye[0][0] - eye[3][0],
      eye[0][1] - eye[3][1]
    );
    return (vertical1 + vertical2) / (2.0 * horizontal);
  };

  const detectBlink = (predictions) => {
    if (!predictions || predictions.length === 0) return;

    const keypoints = predictions[0].keypoints;
    
    const leftEyeIndices = [33, 160, 158, 133, 153, 144];
    const rightEyeIndices = [362, 385, 387, 263, 373, 380];
    
    const leftEye = leftEyeIndices.map(i => [keypoints[i].x, keypoints[i].y]);
    const rightEye = rightEyeIndices.map(i => [keypoints[i].x, keypoints[i].y]);
    
    const leftEAR = calculateEyeAspectRatio(leftEye);
    const rightEAR = calculateEyeAspectRatio(rightEye);
    const avgEAR = (leftEAR + rightEAR) / 2;
    
    const EAR_THRESHOLD = 0.21;
    const currentlyBlinking = avgEAR < EAR_THRESHOLD;
    
    if (currentlyBlinking && !isBlinking) {
      setIsBlinking(true);
      setBlinkCount(prev => prev + 1);
      lastBlinkTsRef.current = Date.now();
      
      if (focusedTarget !== null) {
        handleBlinkClick(focusedTarget);
      }
      
      blinkTimerRef.current = setTimeout(() => {
        setIsBlinking(false);
      }, 200);
    }
  };

  const calculateGazePosition = (predictions) => {
    if (!predictions || predictions.length === 0) return null;

    const keypoints = predictions[0].keypoints;
    
    // 虹彩のキーポイント
    const leftIris = [469, 470, 471, 472];
    const rightIris = [474, 475, 476, 477];
    const leftEyeCorners = { inner: 133, outer: 33, top: 159, bottom: 145 };
    const rightEyeCorners = { inner: 362, outer: 263, top: 386, bottom: 374 };
    
    const leftIrisPoints = leftIris.map(i => keypoints[i]);
    const rightIrisPoints = rightIris.map(i => keypoints[i]);
    
    const leftIrisCenter = {
      x: leftIrisPoints.reduce((sum, p) => sum + p.x, 0) / 4,
      y: leftIrisPoints.reduce((sum, p) => sum + p.y, 0) / 4
    };
    
    const rightIrisCenter = {
      x: rightIrisPoints.reduce((sum, p) => sum + p.x, 0) / 4,
      y: rightIrisPoints.reduce((sum, p) => sum + p.y, 0) / 4
    };

    const norm = (v, min, max) => {
      const denom = max - min;
      if (denom <= 0) return 0.5;
      return Math.min(1, Math.max(0, (v - min) / denom));
    };

    const getEyeRange = (eye) => {
      const minX = Math.min(keypoints[eye.inner].x, keypoints[eye.outer].x);
      const maxX = Math.max(keypoints[eye.inner].x, keypoints[eye.outer].x);
      const minY = Math.min(keypoints[eye.top].y, keypoints[eye.bottom].y);
      const maxY = Math.max(keypoints[eye.top].y, keypoints[eye.bottom].y);
      return { minX, minY, maxX, maxY };
    };

    const leftBox = getEyeRange(leftEyeCorners);
    const rightBox = getEyeRange(rightEyeCorners);

    const leftNorm = {
      x: norm(leftIrisCenter.x, leftBox.minX, leftBox.maxX),
      y: norm(leftIrisCenter.y, leftBox.minY, leftBox.maxY)
    };
    const rightNorm = {
      x: norm(rightIrisCenter.x, rightBox.minX, rightBox.maxX),
      y: norm(rightIrisCenter.y, rightBox.minY, rightBox.maxY)
    };
    
    const gazeX = (leftNorm.x + rightNorm.x) / 2;
    const gazeY = (leftNorm.y + rightNorm.y) / 2;
    
    return { x: gazeX, y: gazeY };
  };

  const mapGazeToScreen = (gazeX, gazeY) => {
    if (calibrationDataRef.current.length < 9) {
      // キャリブレーション前は単純なマッピング（正規化座標 0..1 を想定）
      return {
        x: Math.max(0, Math.min(100, gazeX * 100)),
        y: Math.max(0, Math.min(100, gazeY * 100))
      };
    }
    
    const bounds = calibrationBoundsRef.current;
    if (bounds) {
      const minRange = 0.15;
      const rangeX = Math.max(bounds.maxX - bounds.minX, minRange);
      const rangeY = Math.max(bounds.maxY - bounds.minY, minRange);
      const centerX = (bounds.maxX + bounds.minX) / 2;
      const centerY = (bounds.maxY + bounds.minY) / 2;
      const minX = centerX - rangeX / 2;
      const minY = centerY - rangeY / 2;
      const gain = 1.6;
      const nxRaw = (gazeX - minX) / rangeX;
      const nyRaw = (gazeY - minY) / rangeY;
      const nx = Math.max(0, Math.min(1, (nxRaw - 0.5) * gain + 0.5));
      const ny = Math.max(0, Math.min(1, (nyRaw - 0.5) * gain + 0.5));
      return { x: nx * 100, y: ny * 100 };
    }

    // キャリブレーション後は重み付き補間
    const cal = calibrationDataRef.current;
    let totalWeight = 0;
    let weightedX = 0;
    let weightedY = 0;
    
    cal.forEach(point => {
      const distance = Math.hypot(gazeX - point.gazeX, gazeY - point.gazeY);
      const weight = 1 / (distance + 1);
      totalWeight += weight;
      weightedX += point.screenX * weight;
      weightedY += point.screenY * weight;
    });
    
    return {
      x: Math.max(0, Math.min(100, weightedX / totalWeight)),
      y: Math.max(0, Math.min(100, weightedY / totalWeight))
    };
  };

  const handleBlinkClick = (targetId) => {
    setClickTargets(prev => 
      prev.map(target => 
        target.id === targetId 
          ? { ...target, clicked: !target.clicked }
          : target
      )
    );
  };

  const detectFace = async () => {
    if (!detectorRef.current || !videoRef.current || !isTrackingRef.current) return;
    if (isEstimatingRef.current) return;

    try {
      if (videoRef.current.readyState < 2 || videoRef.current.videoWidth === 0) {
        return;
      }
      isEstimatingRef.current = true;
      const predictions = await detectorRef.current.estimateFaces(videoRef.current, {
        flipHorizontal: true
      });

      if (canvasRef.current && predictions.length > 0) {
        const ctx = canvasRef.current.getContext('2d');
        const video = videoRef.current;
        
        canvasRef.current.width = video.videoWidth;
        canvasRef.current.height = video.videoHeight;
        
        ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
        
        const keypoints = predictions[0].keypoints;
        
        // 顔のランドマークを描画
        ctx.fillStyle = 'rgba(0, 255, 0, 0.5)';
        keypoints.forEach(point => {
          ctx.beginPath();
          ctx.arc(point.x, point.y, 1, 0, 2 * Math.PI);
          ctx.fill();
        });
        
        // 虹彩を強調表示
        const leftIris = [469, 470, 471, 472];
        const rightIris = [474, 475, 476, 477];
        
        ctx.fillStyle = 'rgba(255, 0, 0, 0.8)';
        [...leftIris, ...rightIris].forEach(i => {
          ctx.beginPath();
          ctx.arc(keypoints[i].x, keypoints[i].y, 3, 0, 2 * Math.PI);
          ctx.fill();
        });
      }

      if (!calibrationMode) {
        detectBlink(predictions);
      }
      
      const gaze = calculateGazePosition(predictions);
      if (gaze) {
        latestGazeRef.current = gaze;
        latestGazeTsRef.current = Date.now();
        const screenGaze = mapGazeToScreen(gaze.x, gaze.y);
        const alpha = 0.2;
        const prev = smoothedGazeRef.current;
        const now = Date.now();
        const blinkFreezeMs = 250;
        const inBlinkFreeze = isBlinking || (now - lastBlinkTsRef.current < blinkFreezeMs);
        const next = inBlinkFreeze
          ? lastStableGazeRef.current
          : {
              x: prev.x + (screenGaze.x - prev.x) * alpha,
              y: prev.y + (screenGaze.y - prev.y) * alpha
            };
        smoothedGazeRef.current = next;
        if (!inBlinkFreeze) lastStableGazeRef.current = next;
        setGazePosition(next);
        
        if (!calibrationMode) {
          const hoveredTarget = clickTargets.find(target => {
            const dx = Math.abs(screenGaze.x - target.x);
            const dy = Math.abs(screenGaze.y - target.y);
            return dx < 8 && dy < 8;
          });
          
          if (hoveredTarget && hoveredTarget.id !== focusedTarget) {
            setFocusedTarget(hoveredTarget.id);
            if (focusTimerRef.current) clearTimeout(focusTimerRef.current);
          } else if (!hoveredTarget) {
            setFocusedTarget(null);
            if (focusTimerRef.current) clearTimeout(focusTimerRef.current);
          }
        }
      } else {
        latestGazeRef.current = null;
        latestGazeTsRef.current = 0;
      }

    } catch (err) {
      console.error('顔検出エラー:', err);
    } finally {
      isEstimatingRef.current = false;
    }
  };

  const startTracking = async () => {
    const cameraOk = await startCamera();
    if (!cameraOk) return;
    
    setTimeout(async () => {
      const loaded = await loadFaceMesh();
      if (loaded) {
        isTrackingRef.current = true;
        setIsTracking(true);
        if (!detectIntervalRef.current) {
          detectIntervalRef.current = setInterval(detectFace, 33);
        }
      }
    }, 1000);
  };

  const stopTracking = () => {
    isTrackingRef.current = false;
    setIsTracking(false);
    if (animationFrameRef.current) {
      cancelAnimationFrame(animationFrameRef.current);
    }
    if (detectIntervalRef.current) {
      clearInterval(detectIntervalRef.current);
      detectIntervalRef.current = null;
    }
    if (videoRef.current && videoRef.current.srcObject) {
      videoRef.current.srcObject.getTracks().forEach(track => track.stop());
    }
  };

  const startCalibration = () => {
    setCalibrationMode(true);
    calibrationDataRef.current = [];
    calibrationBoundsRef.current = null;
    setCurrentCalibrationIndex(0);
    setCalibrationPoints([
      { x: 10, y: 10 }, { x: 50, y: 10 }, { x: 90, y: 10 },
      { x: 10, y: 50 }, { x: 50, y: 50 }, { x: 90, y: 50 },
      { x: 10, y: 90 }, { x: 50, y: 90 }, { x: 90, y: 90 }
    ]);
  };

  const recordCalibrationPoint = async (screenX, screenY, index) => {
    if (!detectorRef.current || !videoRef.current || isCalibrating) {
      console.log('キャリブレーション中、または検出器が準備できていません');
      return;
    }
    
    setIsCalibrating(true);
    console.log(`キャリブレーションポイント ${index + 1}/9 を記録中...`);
    
    try {
      // 最新の検出が来るまで少し待つ（初回クリック直後の空振り対策）
      const waitForGaze = async (timeoutMs) => {
        const start = Date.now();
        while (Date.now() - start < timeoutMs) {
          if (latestGazeRef.current) return true;
          await new Promise(resolve => setTimeout(resolve, 50));
        }
        return false;
      };
      await waitForGaze(2000);

      // 複数回サンプリングして平均を取る（検出ループの最新値を利用）
      const samples = [];
      for (let i = 0; i < 5; i++) {
        const gaze = latestGazeRef.current;
        const isFresh = latestGazeTsRef.current && (Date.now() - latestGazeTsRef.current < 300);
        if (gaze && isFresh) {
          samples.push(gaze);
        } else if (detectorRef.current && videoRef.current) {
          const predictions = await detectorRef.current.estimateFaces(videoRef.current);
          if (predictions && predictions.length > 0) {
            const fallbackGaze = calculateGazePosition(predictions);
            if (fallbackGaze) samples.push(fallbackGaze);
          }
        }
        await new Promise(resolve => setTimeout(resolve, 100));
      }
      
      if (samples.length > 0) {
        const avgGaze = {
          x: samples.reduce((sum, s) => sum + s.x, 0) / samples.length,
          y: samples.reduce((sum, s) => sum + s.y, 0) / samples.length
        };
        
        calibrationDataRef.current.push({
          screenX,
          screenY,
          gazeX: avgGaze.x,
          gazeY: avgGaze.y
        });
        
        console.log(`ポイント記録成功: Screen(${screenX}, ${screenY}) -> Gaze(${avgGaze.x.toFixed(1)}, ${avgGaze.y.toFixed(1)})`);
        
        setCurrentCalibrationIndex(prev => prev + 1);
        
        if (calibrationDataRef.current.length === 9) {
          const xs = calibrationDataRef.current.map(p => p.gazeX);
          const ys = calibrationDataRef.current.map(p => p.gazeY);
          calibrationBoundsRef.current = {
            minX: Math.min(...xs),
            maxX: Math.max(...xs),
            minY: Math.min(...ys),
            maxY: Math.max(...ys)
          };
          console.log('キャリブレーション完了！');
          setCalibrationMode(false);
          setCalibrationPoints([]);
          setCurrentCalibrationIndex(0);
        }
      } else {
        console.warn('顔が検出されませんでした。もう一度試してください。');
        alert('顔が検出されませんでした。カメラに顔が映っていることを確認してください。');
      }
    } catch (err) {
      console.error('キャリブレーションエラー:', err);
      alert('キャリブレーションエラー: ' + err.message);
    } finally {
      setIsCalibrating(false);
    }
  };

  return (
    <div style={{
      width: '100vw',
      height: '100vh',
      background: 'linear-gradient(135deg, #0a0e27 0%, #1a1f3a 50%, #2a1f3a 100%)',
      position: 'relative',
      overflow: 'hidden',
      fontFamily: '"Space Mono", "Courier New", monospace',
      color: '#e0e0ff'
    }}>
      <div style={{
        position: 'absolute',
        top: 0,
        left: 0,
        width: '100%',
        height: '100%',
        background: 'radial-gradient(circle at 30% 50%, rgba(100, 50, 255, 0.1) 0%, transparent 50%)',
        pointerEvents: 'none'
      }} />
      
      <div style={{
        position: 'absolute',
        top: '30px',
        left: '50%',
        transform: 'translateX(-50%)',
        textAlign: 'center',
        zIndex: 100
      }}>
        <h1 style={{
          fontSize: '2.5rem',
          fontWeight: 700,
          margin: 0,
          background: 'linear-gradient(90deg, #00ffff, #ff00ff)',
          WebkitBackgroundClip: 'text',
          WebkitTextFillColor: 'transparent',
          textShadow: '0 0 30px rgba(0, 255, 255, 0.3)',
          letterSpacing: '0.1em'
        }}>
          視線追跡システム
        </h1>
        <p style={{
          fontSize: '0.9rem',
          color: '#a0a0ff',
          marginTop: '10px',
          letterSpacing: '0.05em'
        }}>
          Eye Tracking & Blink Detection
        </p>
      </div>

      <div style={{
        position: 'absolute',
        top: '50%',
        left: '30px',
        transform: 'translateY(-50%)',
        background: 'rgba(20, 20, 40, 0.8)',
        backdropFilter: 'blur(10px)',
        padding: '25px',
        borderRadius: '15px',
        border: '1px solid rgba(100, 100, 255, 0.3)',
        boxShadow: '0 8px 32px rgba(0, 0, 0, 0.3)',
        minWidth: '250px',
        zIndex: 50
      }}>
        <div style={{ marginBottom: '20px', position: 'relative' }}>
          <video
            ref={videoRef}
            style={{
              width: '250px',
              height: 'auto',
              borderRadius: '10px',
              border: '2px solid rgba(0, 255, 255, 0.3)',
              display: 'block'
            }}
            playsInline
            muted
          />
          <canvas
            ref={canvasRef}
            style={{
              position: 'absolute',
              top: 0,
              left: 0,
              width: '250px',
              height: 'auto',
              borderRadius: '10px',
              pointerEvents: 'none'
            }}
          />
        </div>

        <div style={{ display: 'flex', gap: '10px', marginBottom: '20px' }}>
          {!isTracking ? (
            <button
              onClick={startTracking}
              style={{
                flex: 1,
                padding: '12px',
                background: 'linear-gradient(135deg, #00ffff, #0088ff)',
                border: 'none',
                borderRadius: '8px',
                color: '#000',
                fontWeight: 700,
                cursor: 'pointer',
                fontSize: '0.9rem',
                transition: 'all 0.3s ease',
                boxShadow: '0 4px 15px rgba(0, 255, 255, 0.3)'
              }}
              onMouseEnter={e => e.target.style.transform = 'translateY(-2px)'}
              onMouseLeave={e => e.target.style.transform = 'translateY(0)'}
            >
              開始
            </button>
          ) : (
            <button
              onClick={stopTracking}
              style={{
                flex: 1,
                padding: '12px',
                background: 'linear-gradient(135deg, #ff0080, #ff0040)',
                border: 'none',
                borderRadius: '8px',
                color: '#fff',
                fontWeight: 700,
                cursor: 'pointer',
                fontSize: '0.9rem',
                transition: 'all 0.3s ease',
                boxShadow: '0 4px 15px rgba(255, 0, 128, 0.3)'
              }}
              onMouseEnter={e => e.target.style.transform = 'translateY(-2px)'}
              onMouseLeave={e => e.target.style.transform = 'translateY(0)'}
            >
              停止
            </button>
          )}
        </div>

        {isTracking && !calibrationMode && (
          <button
            onClick={startCalibration}
            style={{
              width: '100%',
              padding: '12px',
              background: 'linear-gradient(135deg, #ff00ff, #8800ff)',
              border: 'none',
              borderRadius: '8px',
              color: '#fff',
              fontWeight: 700,
              cursor: 'pointer',
              fontSize: '0.9rem',
              marginBottom: '20px',
              transition: 'all 0.3s ease',
              boxShadow: '0 4px 15px rgba(255, 0, 255, 0.3)'
            }}
            onMouseEnter={e => e.target.style.transform = 'translateY(-2px)'}
            onMouseLeave={e => e.target.style.transform = 'translateY(0)'}
          >
            キャリブレーション開始
          </button>
        )}

        <div style={{
          background: 'rgba(0, 0, 0, 0.3)',
          padding: '15px',
          borderRadius: '10px',
          fontSize: '0.85rem',
          lineHeight: '1.8'
        }}>
          <div style={{ marginBottom: '8px', display: 'flex', justifyContent: 'space-between' }}>
            <span style={{ color: '#00ffff' }}>視線 X:</span>
            <span style={{ fontWeight: 700 }}>{gazePosition.x.toFixed(1)}%</span>
          </div>
          <div style={{ marginBottom: '8px', display: 'flex', justifyContent: 'space-between' }}>
            <span style={{ color: '#00ffff' }}>視線 Y:</span>
            <span style={{ fontWeight: 700 }}>{gazePosition.y.toFixed(1)}%</span>
          </div>
          <div style={{ marginBottom: '8px', display: 'flex', justifyContent: 'space-between' }}>
            <span style={{ color: '#ff00ff' }}>瞬き回数:</span>
            <span style={{ fontWeight: 700 }}>{blinkCount}</span>
          </div>
          <div style={{ display: 'flex', justifyContent: 'space-between' }}>
            <span style={{ color: isBlinking ? '#ff0080' : '#888' }}>状態:</span>
            <span style={{ fontWeight: 700, color: isBlinking ? '#ff0080' : '#0f0' }}>
              {isBlinking ? '瞬き中' : '開眼'}
            </span>
          </div>
          {calibrationDataRef.current.length > 0 && (
            <div style={{ marginTop: '8px', display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: '#ffff00' }}>較正:</span>
              <span style={{ fontWeight: 700, color: '#0f0' }}>{calibrationDataRef.current.length}/9</span>
            </div>
          )}
        </div>
      </div>

      <div style={{
        position: 'absolute',
        top: '50%',
        right: '30px',
        transform: 'translateY(-50%)',
        background: 'rgba(20, 20, 40, 0.8)',
        backdropFilter: 'blur(10px)',
        padding: '20px',
        borderRadius: '15px',
        border: '1px solid rgba(100, 100, 255, 0.3)',
        boxShadow: '0 8px 32px rgba(0, 0, 0, 0.3)',
        maxWidth: '300px',
        zIndex: 50
      }}>
        <h3 style={{
          margin: '0 0 15px 0',
          color: '#00ffff',
          fontSize: '1.1rem',
          letterSpacing: '0.05em'
        }}>
          使い方
        </h3>
        <ul style={{
          fontSize: '0.85rem',
          lineHeight: '1.8',
          paddingLeft: '20px',
          margin: 0,
          color: '#c0c0ff'
        }}>
          <li>「開始」ボタンでカメラを起動</li>
          <li>キャリブレーションで精度向上</li>
          <li>画面に表示される点を順番にクリック</li>
          <li>視線でターゲットを見る</li>
          <li>瞬きでクリック動作</li>
        </ul>
      </div>

      <div style={{
        position: 'absolute',
        top: '50%',
        left: '50%',
        transform: 'translate(-50%, -50%)',
        width: '60%',
        height: '60%',
        pointerEvents: 'none'
      }}>
        {clickTargets.map(target => (
          <div
            key={target.id}
            style={{
              position: 'absolute',
              left: `${target.x}%`,
              top: `${target.y}%`,
              transform: 'translate(-50%, -50%)',
              width: '80px',
              height: '80px',
              borderRadius: '50%',
              background: target.clicked 
                ? 'linear-gradient(135deg, #00ff88, #00ffff)'
                : 'linear-gradient(135deg, rgba(100, 100, 255, 0.3), rgba(200, 100, 255, 0.3))',
              border: focusedTarget === target.id 
                ? '3px solid #ff00ff'
                : '2px solid rgba(255, 255, 255, 0.3)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              fontSize: '1.5rem',
              fontWeight: 700,
              color: target.clicked ? '#000' : '#fff',
              boxShadow: focusedTarget === target.id
                ? '0 0 30px rgba(255, 0, 255, 0.6), inset 0 0 20px rgba(255, 255, 255, 0.2)'
                : target.clicked
                ? '0 0 20px rgba(0, 255, 136, 0.6)'
                : '0 4px 15px rgba(0, 0, 0, 0.3)',
              transition: 'all 0.3s ease',
              animation: focusedTarget === target.id ? 'pulse 1s infinite' : 'none',
              pointerEvents: 'auto',
              cursor: 'pointer'
            }}
          >
            {target.clicked ? '✓' : target.id}
          </div>
        ))}

        <div
          style={{
            position: 'absolute',
            left: `${gazePosition.x}%`,
            top: `${gazePosition.y}%`,
            transform: 'translate(-50%, -50%)',
            width: '20px',
            height: '20px',
            borderRadius: '50%',
            background: 'radial-gradient(circle, rgba(0, 255, 255, 0.8) 0%, rgba(0, 255, 255, 0) 70%)',
            border: '2px solid #00ffff',
            boxShadow: '0 0 20px rgba(0, 255, 255, 0.8)',
            pointerEvents: 'none',
            transition: 'all 0.1s ease'
          }}
        />
      </div>

      {calibrationMode && calibrationPoints.length > 0 && (
        <div style={{
          position: 'absolute',
          top: 0,
          left: 0,
          width: '100%',
          height: '100%',
          background: 'rgba(0, 0, 0, 0.85)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          zIndex: 200
        }}>
          <div style={{ textAlign: 'center', width: '100%', height: '100%', position: 'relative' }}>
            <div style={{ position: 'absolute', top: '50px', left: '50%', transform: 'translateX(-50%)' }}>
              <h2 style={{
                color: '#00ffff',
                marginBottom: '20px',
                fontSize: '2rem'
              }}>
                キャリブレーション中... ({currentCalibrationIndex + 1}/9)
              </h2>
              <p style={{
                color: '#fff',
                fontSize: '1.2rem'
              }}>
                {isCalibrating ? '計測中...' : '光る点をクリックしてください'}
              </p>
            </div>
            {calibrationPoints.map((point, idx) => (
              <div
                key={idx}
                onClick={() => !isCalibrating && idx === currentCalibrationIndex && recordCalibrationPoint(point.x, point.y, idx)}
                style={{
                  position: 'absolute',
                  left: `${point.x}%`,
                  top: `${point.y}%`,
                  transform: 'translate(-50%, -50%)',
                  width: idx === currentCalibrationIndex ? '60px' : '40px',
                  height: idx === currentCalibrationIndex ? '60px' : '40px',
                  borderRadius: '50%',
                  background: idx < currentCalibrationIndex
                    ? 'rgba(0, 255, 136, 0.5)'
                    : idx === currentCalibrationIndex
                    ? (isCalibrating ? 'linear-gradient(135deg, #ffff00, #ff8800)' : 'linear-gradient(135deg, #ff00ff, #00ffff)')
                    : 'rgba(255, 255, 255, 0.3)',
                  cursor: idx === currentCalibrationIndex && !isCalibrating ? 'pointer' : 'default',
                  border: idx === currentCalibrationIndex ? '3px solid #fff' : '2px solid rgba(255, 255, 255, 0.5)',
                  boxShadow: idx === currentCalibrationIndex
                    ? '0 0 40px rgba(255, 0, 255, 0.8)'
                    : idx < currentCalibrationIndex
                    ? '0 0 20px rgba(0, 255, 136, 0.5)'
                    : '0 0 20px rgba(255, 255, 255, 0.3)',
                  animation: idx === currentCalibrationIndex && !isCalibrating ? 'pulse 1.5s infinite' : 'none',
                  transition: 'all 0.3s ease',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  fontSize: '1.5rem',
                  color: '#fff',
                  fontWeight: 700
                }}
              >
                {idx < currentCalibrationIndex ? '✓' : idx === currentCalibrationIndex ? (idx + 1) : ''}
              </div>
            ))}
          </div>
        </div>
      )}

      <style>{`
        @keyframes pulse {
          0%, 100% { transform: translate(-50%, -50%) scale(1); }
          50% { transform: translate(-50%, -50%) scale(1.15); }
        }
        
        @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&display=swap');
      `}</style>
    </div>
  );
}

export default App;
