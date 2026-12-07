const FINGER_BASES = [5, 9, 13, 17];
const HOLD_MS = { point: 40, select: 105, pinch: 70, fist: 155, palm: 105, idle: 85 };

function handShape(hand, xScale, zooming) {
  const distance = (a, b) => Math.hypot((hand[a].x - hand[b].x) * xScale,
    hand[a].y - hand[b].y, (hand[a].z - hand[b].z) * xScale);
  const palmSize = Math.max(distance(0, 9), distance(5, 17), 1e-6);
  const fingers = FINGER_BASES.map(base => {
    const tip = base + 3;
    const span = distance(base, tip);
    const length = distance(base, base + 1) + distance(base + 1, base + 2) + distance(base + 2, tip);
    const reach = (distance(0, tip) - distance(0, base + 1)) / palmSize;
    const straightness = span / Math.max(length, 1e-6);
    return {
      extended: straightness > .81 && reach > .035,
      curled: straightness < .73 || reach < -.09,
      span: span / palmSize,
      reach,
    };
  });
  const [index, middle, ring, pinky] = fingers;
  const gap = distance(4, 8) / palmSize;
  const thumbSpread = distance(4, 17) / palmSize;
  const indexAwayFromPalm = index.span > .44 || index.reach > -.14;
  const fist = fingers.every(finger => !finger.extended)
    && fingers.filter(finger => finger.curled).length >= 3
    && !indexAwayFromPalm && thumbSpread < 1.15;
  const palm = fingers.every(finger => finger.extended);
  const aim = index.extended && !ring.extended && !pinky.extended;
  const touching = gap < .35 && indexAwayFromPalm;
  const thumbTucked = thumbSpread < .77 && distance(4, 5) / palmSize < .62;

  if (fist) return { pose: 'fist', gap };
  if (touching) return { pose: 'pinch', gap };
  if (palm) return { pose: 'palm', gap };
  if (aim && middle.extended) return { pose: 'select', gap };
  if (zooming && !(aim && thumbTucked)) return { pose: 'pinch', gap };
  return { pose: aim ? 'point' : 'idle', gap };
}

export class HandGestures {
  constructor() {
    this.reset();
  }

  reset() {
    this.pose = 'idle';
    this.candidate = 'idle';
    this.candidateSince = 0;
    this.lastSeen = -Infinity;
    this.smoothedGap = null;
    this.appliedGap = null;
  }

  update(hand, timestamp, aspect, worldHand) {
    if (!hand) {
      if (timestamp - this.lastSeen > 140) this.reset();
      this.smoothedGap = null;
      this.appliedGap = null;
      return { pose: this.pose, tracked: false };
    }
    if (timestamp - this.lastSeen > 550) this.reset();
    this.lastSeen = timestamp;
    // Use the hand's 3D shape for poses and image coordinates for aiming.
    const { pose, gap } = handShape(worldHand ?? hand, worldHand ? 1 : aspect, this.pose === 'pinch');
    if (pose !== this.candidate) {
      this.candidate = pose;
      this.candidateSince = timestamp;
    }
    const changed = pose !== this.pose && timestamp - this.candidateSince >= HOLD_MS[pose];
    if (changed) {
      this.pose = pose;
      this.smoothedGap = null;
      this.appliedGap = null;
    }
    const gesture = { pose: this.pose, tracked: true };
    if (this.pose === 'point' || this.pose === 'select') {
      gesture.point = hand[8];
      gesture.confirming = pose === 'select';
    }
    if (changed && this.pose === 'fist') gesture.rotate = true;
    if (changed && this.pose === 'palm') gesture.rotate = false;
    if (this.pose === 'pinch' && pose === 'pinch') gesture.zoom = this.zoomFactor(gap);
    return gesture;
  }

  zoomFactor(gap) {
    this.smoothedGap = this.smoothedGap === null ? gap : this.smoothedGap * .4 + gap * .6;
    this.appliedGap ??= this.smoothedGap;
    const delta = this.smoothedGap - this.appliedGap;
    if (Math.abs(delta) < .018) return 1;
    this.appliedGap = this.smoothedGap;
    return Math.exp(1.35 * Math.max(-.15, Math.min(.15, delta)));
  }
}

export function mirroredCoverPoint(point, videoWidth, videoHeight, width, height) {
  const scale = Math.max(width / videoWidth, height / videoHeight);
  const scaledWidth = scale * videoWidth;
  const scaledHeight = scale * videoHeight;
  return {
    x: (1 - point.x) * scaledWidth - (scaledWidth - width) / 2,
    y: point.y * scaledHeight - (scaledHeight - height) / 2,
  };
}

export class HandTracking {
  constructor(video, onGesture, onError) {
    this.video = video;
    this.onGesture = onGesture;
    this.onError = onError;
    this.gestures = new HandGestures();
    this.model = null;
    this.stream = null;
    this.frame = null;
  }

  async start() {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('Open the viewer on localhost or HTTPS to use the camera.');
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: 'user', width: { ideal: 960 }, height: { ideal: 540 } },
      });
      this.video.srcObject = this.stream;
      this.video.hidden = false;
      await this.video.play();
      if (!this.model) {
        const { FilesetResolver, HandLandmarker } = await import('@mediapipe/tasks-vision');
        const assets = `${import.meta.env.BASE_URL}mediapipe`;
        const fileset = await FilesetResolver.forVisionTasks(`${assets}/wasm`);
        this.model = await HandLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: `${assets}/hand_landmarker.task`, delegate: 'CPU' },
          runningMode: 'VIDEO',
          numHands: 1,
          minHandDetectionConfidence: .45,
          minHandPresenceConfidence: .45,
          minTrackingConfidence: .5,
        });
      }
      for (const track of this.stream.getVideoTracks()) {
        if (track.readyState === 'ended') throw new Error('The camera stopped.');
        track.addEventListener('ended', () => this.fail(new Error('The camera stopped.')), { once: true });
      }
      this.lastTime = -1;
      this.lastRun = -Infinity;
      this.frame = requestAnimationFrame(time => this.track(time));
    } catch (error) {
      this.stop();
      throw error;
    }
  }

  track(time) {
    if (!this.stream) return;
    try {
      const video = this.video;
      if (video.readyState >= 2 && video.currentTime !== this.lastTime && time - this.lastRun >= 32) {
        this.lastTime = video.currentTime;
        this.lastRun = time;
        const result = this.model.detectForVideo(video, time);
        this.onGesture(this.gestures.update(result.landmarks[0], time, video.videoWidth / video.videoHeight,
          result.worldLandmarks[0]));
      }
      this.frame = requestAnimationFrame(next => this.track(next));
    } catch (error) {
      this.fail(error);
    }
  }

  fail(error) {
    this.stop();
    this.onError(error);
  }

  stop() {
    if (this.frame !== null) cancelAnimationFrame(this.frame);
    this.frame = null;
    for (const track of this.stream?.getTracks() || []) track.stop();
    this.stream = null;
    this.video.srcObject = null;
    this.video.hidden = true;
    this.gestures.reset();
    this.onGesture({ pose: 'idle', tracked: false, rotate: false });
  }
}
