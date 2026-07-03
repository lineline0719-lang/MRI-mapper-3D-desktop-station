// WebGL 3D Volume Rendering Viewer - viewer.js

// ユーザー設定のグローバル状態
const uiState = {
    renderMode: 1, // 0 = MIP, 1 = Volume, 2 = Isovalue
    thresholdMin: 30 / 255.0,
    thresholdMax: 255 / 255.0,
    opacityMultiplier: 1.0,
    isovalue: 80 / 255.0,
    colormap: 0, // 0 = Grayscale, 1 = Bone, 2 = Rainbow, 3 = Cool
    steps: 256
};

// 頂点シェーダー (Vertex Shader - GLSL 300 es)
const vertexShader = `
    out vec3 vLocalPos;
    out vec3 vCamLocalPos;
    uniform vec3 uCameraModelPos;

    void main() {
        // ローカル座標は [-0.5, 0.5] なので、テクスチャ座標 [0.0, 1.0] に変換して Fragment に送る
        vLocalPos = position + vec3(0.5);
        vCamLocalPos = uCameraModelPos + vec3(0.5);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
`;

// フラグメントシェーダー (Fragment Shader - GLSL 300 es - GPU Ray-marching)
const fragmentShader = `
    precision highp float;
    precision highp sampler3D;

    in vec3 vLocalPos;
    in vec3 vCamLocalPos;

    uniform sampler3D uVolumeTex;
    uniform int uRenderMode; // 0 = MIP, 1 = Volume, 2 = Isovalue
    uniform float uThresholdMin;
    uniform float uThresholdMax;
    uniform float uOpacityMultiplier;
    uniform float uIsovalue;
    uniform int uColormap; // 0 = Grayscale, 1 = Bone, 2 = Rainbow, 3 = Cool
    uniform int uSteps;

    out vec4 fragColor;

    // 半透明キューブ [0,1]^3 に対するレイの交点計算
    vec2 hitBox(vec3 ro, vec3 rd) {
        // 0除算や符号反転によるピクセル欠損を防ぐため、ゼロに近い方向成分を極小の安全な値に置き換える
        vec3 safe_rd = rd;
        if (abs(safe_rd.x) < 1e-6) safe_rd.x = safe_rd.x >= 0.0 ? 1e-6 : -1e-6;
        if (abs(safe_rd.y) < 1e-6) safe_rd.y = safe_rd.y >= 0.0 ? 1e-6 : -1e-6;
        if (abs(safe_rd.z) < 1e-6) safe_rd.z = safe_rd.z >= 0.0 ? 1e-6 : -1e-6;

        vec3 invRy = 1.0 / safe_rd;
        vec3 t0 = (vec3(0.0) - ro) * invRy;
        vec3 t1 = (vec3(1.0) - ro) * invRy;
        vec3 tmin = min(t0, t1);
        vec3 tmax = max(t0, t1);
        float tnear = max(max(tmin.x, tmin.y), tmin.z);
        float tfar = min(min(tmax.x, tmax.y), tmax.z);
        return vec2(tnear, tfar);
    }

    // 各カラーマップの輝度マッピング
    vec3 applyColormap(float val, int cmap) {
        if (cmap == 1) { // Bone (骨っぽく淡いピンク・イエロー)
            return vec3(val * 0.95, val * 0.85, val * 0.65);
        } else if (cmap == 2) { // Rainbow (Jetカラーマップ)
            float r = clamp(8.0 * val - 4.5, 0.0, 1.0) * clamp(1.5 - val, 0.0, 1.0) + clamp(1.5 - 8.0 * (val - 1.0), 0.0, 1.0);
            float g = clamp(4.0 * val - 1.5, 0.0, 1.0) * clamp(3.5 - 4.0 * val, 0.0, 1.0);
            float b = clamp(1.5 - 4.0 * val, 0.0, 1.0) + clamp(4.0 * val - 0.5, 0.0, 1.0) * clamp(2.5 - 4.0 * val, 0.0, 1.0);
            return vec3(r, g, b);
        } else if (cmap == 3) { // Cool (シアンからピンクへのグラデーション)
            return vec3(val, 1.0 - val, 1.0);
        }
        return vec3(val); // Grayscale
    }

    void main() {
        vec3 ro = vCamLocalPos;
        vec3 rd = normalize(vLocalPos - vCamLocalPos);

        // キューブへの交点 (tnear: レイ侵入点, tfar: レイ脱出点)
        vec2 hits = hitBox(ro, rd);
        if (hits.x > hits.y || hits.y < 0.0) {
            discard; // 交点なし
        }

        // カメラがキューブの中にいる場合は、カメラ位置からマーチングを開始する
        float t_start = max(0.0, hits.x);
        float t_end = hits.y;

        float t_step = (t_end - t_start) / float(uSteps);
        vec3 step_dir = rd * t_step;
        vec3 p = ro + t_start * rd;

        vec4 accumulatedColor = vec4(0.0);
        float maxVal = 0.0;

        for (int i = 0; i < 512; i++) {
            if (i >= uSteps) break;
            // 範囲外のクリッピング
            if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0 || p.z < 0.0 || p.z > 1.0) {
                break;
            }

            // 3D テクスチャから 8bit 輝度値 [0,1] をサンプリング
            float val = texture(uVolumeTex, p).r;

            // 輝度しきい値フィルタリング
            if (val >= uThresholdMin && val <= uThresholdMax) {
                // しきい値間で正規化
                float normVal = (val - uThresholdMin) / max(uThresholdMax - uThresholdMin, 1e-4);

                if (uRenderMode == 0) {
                    // MIP (最大値投影)
                    maxVal = max(maxVal, normVal);
                } 
                else if (uRenderMode == 1) {
                    // Volume Rendering (不透明度アルファブレンド)
                    float alpha = normVal * 0.05 * uOpacityMultiplier;
                    vec3 c = applyColormap(normVal, uColormap);
                    vec4 c_src = vec4(c * alpha, alpha);
                    
                    // 前方アルファ合成
                    accumulatedColor += c_src * (1.0 - accumulatedColor.a);
                    
                    // 飽和したら終了
                    if (accumulatedColor.a >= 0.95) {
                        accumulatedColor.a = 1.0;
                        break;
                    }
                } 
                else if (uRenderMode == 2) {
                    // Isovalue (特定閾値の等値面抽出)
                    if (normVal >= uIsovalue) {
                        vec3 c = applyColormap(normVal, uColormap);
                        accumulatedColor = vec4(c, 1.0);
                        break;
                    }
                }
            }

            p += step_dir;
        }

        // 最終カラーの適用
        if (uRenderMode == 0) {
            if (maxVal < 0.01) discard;
            fragColor = vec4(applyColormap(maxVal, uColormap), maxVal);
        } else {
            if (accumulatedColor.a < 0.01) discard;
            fragColor = accumulatedColor;
        }
    }
`;

// グローバルオブジェクト定義
let scene, camera, renderer, controls, volumeMesh, volumeMaterial, volumeTexture;
const cameraModelPos = new THREE.Vector3();
let baseScaleX = 1.0, baseScaleY = 1.0, baseScaleZ = 1.0;

// 起動開始
init();

function init() {
    // 1. シーン・カメラ初期化
    scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0a0b0d);

    const container = document.getElementById("canvas-container");
    const width = container.clientWidth;
    const height = container.clientHeight;

    camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 1000);
    camera.position.set(0, 1.2, 2.5);

    // 2. レンダラー初期化 (WebGL2を強制)
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    renderer.setSize(width, height);
    renderer.setPixelRatio(window.devicePixelRatio);
    container.appendChild(renderer.domElement);

    // 3. マウスコントロール
    controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;
    controls.rotateSpeed = 0.8;
    controls.zoomSpeed = 1.2;

    // グリッド・軸ガイドの追加
    const gridHelper = new THREE.GridHelper(3, 30, 0x334455, 0x112233);
    gridHelper.position.y = -0.6;
    scene.add(gridHelper);

    // 4. データロード
    loadVolumeData();

    // 5. 各イベントバインド
    window.addEventListener("resize", onWindowResize);
    setupUIHandlers();
}

function loadVolumeData() {
    // Python WebServer から volume.bin バイナリを取得
    fetch("volume.bin")
        .then(response => {
            if (!response.ok) {
                throw new Error("Volume binary not found");
            }
            return response.arrayBuffer();
        })
        .then(buffer => {
            const dataView = new DataView(buffer);
            
            // ヘッダー読み込み (width, height, depth, spacing_x, spacing_y, spacing_z)
            const w = dataView.getUint32(0, true);
            const h = dataView.getUint32(4, true);
            const d = dataView.getUint32(8, true);
            // 物理間隔が負数のケース、または 0 / NaN の場合に備えて絶対値と 1.0 デフォルトを適用
            const spacingX = Math.abs(dataView.getFloat32(12, true)) || 1.0;
            const spacingY = Math.abs(dataView.getFloat32(16, true)) || 1.0;
            const spacingZ = Math.abs(dataView.getFloat32(20, true)) || 1.0;
            
            console.log(`Loaded Volume dimensions: ${w}x${h}x${d}`);
            console.log(`Spacings: X=${spacingX}, Y=${spacingY}, Z=${spacingZ}`);

            // 輝度データの切り出し (ヘッダーサイズが 24 バイトになったためオフセットを変更)
            const voxelData = new Uint8Array(buffer, 24, w * h * d);

            // Three.js のバージョンによるクラス名変更に対応 (r138以降は Data3DTexture, それ以前は DataTexture3D)
            const TextureConstructor = THREE.Data3DTexture || THREE.DataTexture3D;
            if (!TextureConstructor) {
                throw new Error("Three.js Data3DTexture or DataTexture3D is not available.");
            }

            volumeTexture = new TextureConstructor(voxelData, w, h, d);
            volumeTexture.format = THREE.RedFormat;
            volumeTexture.type = THREE.UnsignedByteType;
            volumeTexture.minFilter = THREE.LinearFilter;
            volumeTexture.magFilter = THREE.LinearFilter;
            volumeTexture.unpackAlignment = 1;
            volumeTexture.needsUpdate = true;

            // 物理サイズ（ミリメートル単位）の計算
            const physicalW = w * spacingX;
            const physicalH = h * spacingY;
            const physicalD = d * spacingZ;
            const maxPhysical = Math.max(physicalW, physicalH, physicalD);

            // 最大寸法を 1.0 に正規化したアスペクト比
            const scaleX = physicalW / maxPhysical;
            const scaleY = physicalH / maxPhysical;
            const scaleZ = physicalD / maxPhysical;

            console.log(`Normalized 3D scales: X=${scaleX.toFixed(3)}, Y=${scaleY.toFixed(3)}, Z=${scaleZ.toFixed(3)}`);

            // ジオメトリ作成 (物理サイズのアスペクト比を維持)
            const geometry = new THREE.BoxGeometry(scaleX, scaleY, scaleZ);

            // シェーダーマテリアルの定義
            volumeMaterial = new THREE.ShaderMaterial({
                vertexShader: vertexShader,
                fragmentShader: fragmentShader,
                side: THREE.BackSide, // 内部に入り込めるように裏面を描画
                transparent: true,
                depthTest: true,
                depthWrite: false,
                glslVersion: THREE.GLSL3, // GLSL 3.0 ES 指定
                uniforms: {
                    uVolumeTex: { value: volumeTexture },
                    uCameraModelPos: { value: new THREE.Vector3() },
                    uRenderMode: { value: uiState.renderMode },
                    uThresholdMin: { value: uiState.thresholdMin },
                    uThresholdMax: { value: uiState.thresholdMax },
                    uOpacityMultiplier: { value: uiState.opacityMultiplier },
                    uIsovalue: { value: uiState.isovalue },
                    uColormap: { value: uiState.colormap },
                    uSteps: { value: uiState.steps }
                }
            });

            volumeMesh = new THREE.Mesh(geometry, volumeMaterial);
            baseScaleX = scaleX;
            baseScaleY = scaleY;
            baseScaleZ = scaleZ;
            volumeMesh.scale.set(baseScaleX, baseScaleY, baseScaleZ);
            scene.add(volumeMesh);

            // UIをローディングからコントロール表示へ切り替え
            document.getElementById("loading").style.display = "none";
            document.getElementById("controls").style.display = "block";

            // アニメーションループ開始
            renderer.setAnimationLoop(animate);
        })
        .catch(error => {
            console.error("Load Volume error:", error);
            document.querySelector("#loading span").innerText = "データのロードに失敗しました: " + error.message;
        });
}

function animate() {
    if (volumeMesh && volumeMaterial) {
        // カメラのワールド座標をローカル(モデル空間)座標に変換してシェーダーに渡す
        cameraModelPos.copy(camera.position);
        volumeMesh.worldToLocal(cameraModelPos);
        volumeMaterial.uniforms.uCameraModelPos.value.copy(cameraModelPos);
    }

    controls.update();
    renderer.render(scene, camera);
}

function onWindowResize() {
    const container = document.getElementById("canvas-container");
    camera.aspect = container.clientWidth / container.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(container.clientWidth, container.clientHeight);
}

// UIの操作ハンドリングと同期
function setupUIHandlers() {
    const renderModeSelect = document.getElementById("render-mode");
    const opacityGroup = document.getElementById("opacity-group");
    const isoGroup = document.getElementById("iso-group");

    // 1. 描画モード切替
    renderModeSelect.addEventListener("change", (e) => {
        const mode = parseInt(e.target.value);
        uiState.renderMode = mode;
        volumeMaterial.uniforms.uRenderMode.value = mode;

        // UI表示制御
        opacityGroup.style.display = mode === 1 ? "flex" : "none";
        isoGroup.style.display = mode === 2 ? "flex" : "none";
    });

    // 2. しきい値スライダー
    const thMinSlider = document.getElementById("threshold-min");
    const thMaxSlider = document.getElementById("threshold-max");
    const valMin = document.getElementById("val-min");
    const valMax = document.getElementById("val-max");

    function updateThreshold() {
        let min = parseInt(thMinSlider.value);
        let max = parseInt(thMaxSlider.value);

        if (min > max) {
            thMinSlider.value = max;
            min = max;
        }

        valMin.innerText = min;
        valMax.innerText = max;

        uiState.thresholdMin = min / 255.0;
        uiState.thresholdMax = max / 255.0;
        volumeMaterial.uniforms.uThresholdMin.value = uiState.thresholdMin;
        volumeMaterial.uniforms.uThresholdMax.value = uiState.thresholdMax;
    }

    thMinSlider.addEventListener("input", updateThreshold);
    thMaxSlider.addEventListener("input", updateThreshold);

    // 3. 不透明度倍率
    const opSlider = document.getElementById("opacity-multiplier");
    const valOp = document.getElementById("val-opacity");
    opSlider.addEventListener("input", (e) => {
        const val = parseFloat(e.target.value);
        valOp.innerText = val.toFixed(2);
        uiState.opacityMultiplier = val;
        volumeMaterial.uniforms.uOpacityMultiplier.value = val;
    });

    // 3.5. Z軸奥行き倍率スライダー
    const zScaleSlider = document.getElementById("z-scale");
    const valZScale = document.getElementById("val-zscale");
    zScaleSlider.addEventListener("input", (e) => {
        const val = parseFloat(e.target.value);
        valZScale.innerText = val.toFixed(1) + "x";
        if (volumeMesh) {
            volumeMesh.scale.z = baseScaleZ * val;
        }
    });

    // 4. 等値面値
    const isoSlider = document.getElementById("iso-value");
    const valIso = document.getElementById("val-iso");
    isoSlider.addEventListener("input", (e) => {
        const val = parseInt(e.target.value);
        valIso.innerText = val;
        uiState.isovalue = val / 255.0;
        volumeMaterial.uniforms.uIsovalue.value = uiState.isovalue;
    });

    // 5. カラーマップ選択
    const colormapSelect = document.getElementById("colormap");
    colormapSelect.addEventListener("change", (e) => {
        const map = parseInt(e.target.value);
        uiState.colormap = map;
        volumeMaterial.uniforms.uColormap.value = map;
    });

    // 6. サンプリングステップ品質
    const stepsSelect = document.getElementById("step-size");
    stepsSelect.addEventListener("change", (e) => {
        const steps = parseInt(e.target.value);
        uiState.steps = steps;
        volumeMaterial.uniforms.uSteps.value = steps;
    });

    // 7. カメラリセットボタン
    document.getElementById("btn-reset").addEventListener("click", () => {
        camera.position.set(0, 1.2, 2.5);
        controls.target.set(0, 0, 0);
        controls.update();
    });
}
