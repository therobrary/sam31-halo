mod ffi;
mod rle;
mod session;
mod tokenizer;

use std::env;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, FromRequest, Multipart, Path as AxumPath, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::Response;
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;
use tower_http::cors::{Any, CorsLayer};
use tracing::{error, info, warn};

use crate::session::{
    decode_rgb_u8, detect_oneshot_unlocked, detect_session_unlocked, segment_oneshot_unlocked,
    segment_session_unlocked, DetectParams, GpuRuntime, SegmentParams, SessionMode, SharedRuntime,
};

#[derive(Serialize)]
struct ErrorBody {
    error: String,
}

type ApiError = (StatusCode, Json<ErrorBody>);

fn api_err(status: StatusCode, msg: impl Into<String>) -> ApiError {
    (status, Json(ErrorBody { error: msg.into() }))
}

async fn run_task<F, T>(f: F) -> Result<T, ApiError>
where
    F: FnOnce() -> Result<T, String> + Send + 'static,
    T: Send + 'static,
{
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, format!("Worker join error: {e}")))?
        .map_err(|e| {
            if e.contains("not found") {
                api_err(StatusCode::NOT_FOUND, e)
            } else {
                api_err(StatusCode::BAD_REQUEST, e)
            }
        })
}

async fn run_gpu<F, T>(rt: SharedRuntime, f: F) -> Result<T, ApiError>
where
    F: FnOnce(&mut GpuRuntime) -> Result<T, String> + Send + 'static,
    T: Send + 'static,
{
    run_task(move || {
        let mut guard = rt.blocking_lock();
        f(&mut guard)
    })
    .await
}

async fn health(State(rt): State<SharedRuntime>) -> Result<Json<crate::session::HealthResponse>, ApiError> {
    let res = run_gpu(rt, |g| Ok(g.health())).await?;
    Ok(Json(res))
}

#[derive(Deserialize, Default)]
struct CreateSessionQuery {
    mode: Option<String>,
}

#[derive(Deserialize)]
struct CreateSessionJson {
    image_base64: String,
    #[serde(default)]
    mode: Option<String>,
}

async fn create_session(
    State(rt): State<SharedRuntime>,
    Query(query): Query<CreateSessionQuery>,
    headers: HeaderMap,
    request: axum::extract::Request,
) -> Result<Json<crate::session::SessionInfoResponse>, ApiError> {
    let ct = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    let (img_bytes, mode_str) = if ct.starts_with("multipart/form-data") {
        let mut mp = Multipart::from_request(request, &rt)
            .await
            .map_err(|e| api_err(StatusCode::BAD_REQUEST, format!("Invalid multipart body: {e}")))?;
        let mut bytes_opt: Option<Vec<u8>> = None;
        let mut field_mode: Option<String> = query.mode.clone();

        while let Some(field) = mp
            .next_field()
            .await
            .map_err(|e| api_err(StatusCode::BAD_REQUEST, format!("Multipart read error: {e}")))?
        {
            match field.name() {
                Some("image") | Some("file") => {
                    let b = field.bytes().await.map_err(|e| {
                        api_err(StatusCode::BAD_REQUEST, format!("Image field read failed: {e}"))
                    })?;
                    bytes_opt = Some(b.to_vec());
                }
                Some("mode") => {
                    let txt = field.text().await.map_err(|e| {
                        api_err(StatusCode::BAD_REQUEST, format!("Mode field read failed: {e}"))
                    })?;
                    if !txt.trim().is_empty() {
                        field_mode = Some(txt.trim().to_string());
                    }
                }
                _ => {}
            }
        }
        let img = bytes_opt.ok_or_else(|| api_err(StatusCode::BAD_REQUEST, "Missing 'image' multipart field"))?;
        (img, field_mode)
    } else if ct.starts_with("application/json") {
        let body = Bytes::from_request(request, &rt)
            .await
            .map_err(|e| api_err(StatusCode::BAD_REQUEST, format!("Body read failed: {e}")))?;
        let parsed: CreateSessionJson = serde_json::from_slice(&body)
            .map_err(|e| api_err(StatusCode::BAD_REQUEST, format!("Invalid JSON: {e}")))?;
        let img = decode_b64_image(&parsed.image_base64)
            .map_err(|e| api_err(StatusCode::BAD_REQUEST, e))?;
        (img, parsed.mode.or(query.mode))
    } else {
        let body = Bytes::from_request(request, &rt)
            .await
            .map_err(|e| api_err(StatusCode::BAD_REQUEST, format!("Body read failed: {e}")))?;
        (body.to_vec(), query.mode)
    };

    let mode = SessionMode::from_str_opt(mode_str.as_deref())
        .map_err(|e| api_err(StatusCode::BAD_REQUEST, e))?;

    let (rgb, w, h) = tokio::task::spawn_blocking(move || decode_rgb_u8(&img_bytes))
        .await
        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, format!("Decode task failed: {e}")))?
        .map_err(|e| api_err(StatusCode::BAD_REQUEST, e))?;

    let resp = run_gpu(rt, move |g| g.create_session(&rgb, w, h, mode)).await?;
    Ok(Json(resp))
}

#[derive(Serialize)]
struct DeleteSessionResponse {
    deleted: bool,
    session_id: String,
}

async fn delete_session(
    State(rt): State<SharedRuntime>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<DeleteSessionResponse>, ApiError> {
    let id_clone = id.clone();
    let deleted = run_gpu(rt, move |g| Ok(g.delete_session(&id_clone))).await?;
    if !deleted {
        return Err(api_err(StatusCode::NOT_FOUND, format!("Session '{id}' not found")));
    }
    Ok(Json(DeleteSessionResponse {
        deleted: true,
        session_id: id,
    }))
}

async fn segment_session(
    State(rt): State<SharedRuntime>,
    AxumPath(id): AxumPath<String>,
    Json(params): Json<SegmentParams>,
) -> Result<Json<crate::session::SegmentResponse>, ApiError> {
    let resp = run_task(move || segment_session_unlocked(&rt, &id, &params)).await?;
    Ok(Json(resp))
}

#[derive(Deserialize)]
struct OneshotSegmentReq {
    image_base64: String,
    #[serde(flatten)]
    params: SegmentParams,
}

async fn segment_oneshot(
    State(rt): State<SharedRuntime>,
    Json(req): Json<OneshotSegmentReq>,
) -> Result<Json<crate::session::SegmentResponse>, ApiError> {
    let img = decode_b64_image(&req.image_base64).map_err(|e| api_err(StatusCode::BAD_REQUEST, e))?;
    let (rgb, w, h) = tokio::task::spawn_blocking(move || decode_rgb_u8(&img))
        .await
        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, format!("Decode task failed: {e}")))?
        .map_err(|e| api_err(StatusCode::BAD_REQUEST, e))?;
    let params = req.params;
    let resp = run_task(move || segment_oneshot_unlocked(&rt, &rgb, w, h, &params)).await?;
    Ok(Json(resp))
}

async fn detect_session(
    State(rt): State<SharedRuntime>,
    AxumPath(id): AxumPath<String>,
    Json(params): Json<DetectParams>,
) -> Result<Json<crate::session::DetectResponse>, ApiError> {
    let resp = run_task(move || detect_session_unlocked(&rt, &id, &params)).await?;
    Ok(Json(resp))
}

#[derive(Deserialize)]
struct OneshotDetectReq {
    image_base64: String,
    #[serde(flatten)]
    params: DetectParams,
}

async fn detect_oneshot(
    State(rt): State<SharedRuntime>,
    Json(req): Json<OneshotDetectReq>,
) -> Result<Json<crate::session::DetectResponse>, ApiError> {
    let img = decode_b64_image(&req.image_base64).map_err(|e| api_err(StatusCode::BAD_REQUEST, e))?;
    let (rgb, w, h) = tokio::task::spawn_blocking(move || decode_rgb_u8(&img))
        .await
        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, format!("Decode task failed: {e}")))?
        .map_err(|e| api_err(StatusCode::BAD_REQUEST, e))?;
    let params = req.params;
    let resp = run_task(move || detect_oneshot_unlocked(&rt, &rgb, w, h, &params)).await?;
    Ok(Json(resp))
}

async fn ws_handler(
    ws: WebSocketUpgrade,
    State(rt): State<SharedRuntime>,
) -> Response {
    ws.on_upgrade(|socket| handle_ws(socket, rt))
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WsClientMsg {
    LoadImage {
        #[serde(default)]
        image_base64: Option<String>,
        #[serde(default)]
        mode: Option<String>,
    },
    Segment {
        #[serde(default)]
        session_id: Option<String>,
        #[serde(flatten)]
        params: SegmentParams,
    },
    Detect {
        #[serde(default)]
        session_id: Option<String>,
        #[serde(flatten)]
        params: DetectParams,
    },
    Close {
        #[serde(default)]
        session_id: Option<String>,
    },
}

async fn handle_ws(socket: WebSocket, rt: SharedRuntime) {
    let (mut sender, mut receiver) = socket.split();
    let mut current_session_id: Option<String> = None;
    let mut pending_binary: Option<Vec<u8>> = None;

    while let Some(msg_res) = receiver.next().await {
        let msg = match msg_res {
            Ok(m) => m,
            Err(e) => {
                warn!("WebSocket receive error: {e}");
                break;
            }
        };

        match msg {
            Message::Binary(bin) => {
                pending_binary = Some(bin);
            }
            Message::Text(txt) => {
                let raw_val: Result<serde_json::Value, _> = serde_json::from_str(&txt);
                let req_id = raw_val.as_ref().ok().and_then(|v| v.get("id").cloned());

                let cmd: WsClientMsg = match serde_json::from_str(&txt) {
                    Ok(c) => c,
                    Err(e) => {
                        let _ = send_ws_err(&mut sender, req_id, format!("Invalid command JSON: {e}")).await;
                        continue;
                    }
                };

                let out_val = match cmd {
                    WsClientMsg::LoadImage { image_base64, mode } => {
                        let img_bytes = match image_base64 {
                            Some(b64) => decode_b64_image(&b64),
                            None => pending_binary
                                .take()
                                .ok_or_else(|| "No image_base64 or binary image frame provided".to_string()),
                        };
                        match img_bytes.and_then(|b| {
                            let m = SessionMode::from_str_opt(mode.as_deref())?;
                            Ok((b, m))
                        }) {
                            Ok((bytes, m)) => {
                                match tokio::task::spawn_blocking(move || decode_rgb_u8(&bytes)).await {
                                    Ok(Ok((rgb, w, h))) => {
                                        let prev = current_session_id.take();
                                        match run_gpu(rt.clone(), move |g| {
                                            if let Some(pid) = prev {
                                                g.delete_session(&pid);
                                            }
                                            g.create_session(&rgb, w, h, m)
                                        })
                                        .await
                                        {
                                            Ok(info) => {
                                                current_session_id = Some(info.session_id.clone());
                                                let mut v = serde_json::to_value(info).unwrap();
                                                v["type"] = serde_json::json!("session");
                                                Ok(v)
                                            }
                                            Err((_, Json(eb))) => Err(eb.error),
                                        }
                                    }
                                    Ok(Err(e)) => Err(e),
                                    Err(e) => Err(format!("Decode failed: {e}")),
                                }
                            }
                            Err(e) => Err(e),
                        }
                    }
                    WsClientMsg::Segment { session_id, params } => {
                        match session_id.or_else(|| current_session_id.clone()) {
                            Some(sid) => {
                                let rt_c = rt.clone();
                                match run_task(move || segment_session_unlocked(&rt_c, &sid, &params)).await {
                                    Ok(resp) => {
                                        let mut v = serde_json::to_value(resp).unwrap();
                                        v["type"] = serde_json::json!("segment");
                                        Ok(v)
                                    }
                                    Err((_, Json(eb))) => Err(eb.error),
                                }
                            }
                            None => Err("No active session; call load_image first".to_string()),
                        }
                    }
                    WsClientMsg::Detect { session_id, params } => {
                        match session_id.or_else(|| current_session_id.clone()) {
                            Some(sid) => {
                                let rt_c = rt.clone();
                                match run_task(move || detect_session_unlocked(&rt_c, &sid, &params)).await {
                                    Ok(resp) => {
                                        let mut v = serde_json::to_value(resp).unwrap();
                                        v["type"] = serde_json::json!("detect");
                                        Ok(v)
                                    }
                                    Err((_, Json(eb))) => Err(eb.error),
                                }
                            }
                            None => Err("No active session; call load_image first".to_string()),
                        }
                    }
                    WsClientMsg::Close { session_id } => {
                        let target = session_id.or_else(|| current_session_id.take());
                        match target {
                            Some(sid) => {
                                if current_session_id.as_deref() == Some(sid.as_str()) {
                                    current_session_id = None;
                                }
                                let sid_copy = sid.clone();
                                let deleted = run_gpu(rt.clone(), move |g| Ok(g.delete_session(&sid_copy)))
                                    .await
                                    .unwrap_or(false);
                                Ok(serde_json::json!({
                                    "type": "closed",
                                    "session_id": sid,
                                    "deleted": deleted
                                }))
                            }
                            None => Ok(serde_json::json!({ "type": "closed", "deleted": false })),
                        }
                    }
                };

                match out_val {
                    Ok(mut v) => {
                        if let Some(id) = req_id {
                            v["id"] = id;
                        }
                        if sender.send(Message::Text(v.to_string())).await.is_err() {
                            break;
                        }
                    }
                    Err(err_msg) => {
                        if send_ws_err(&mut sender, req_id, err_msg).await.is_err() {
                            break;
                        }
                    }
                }
            }
            Message::Ping(p) => {
                if sender.send(Message::Pong(p)).await.is_err() {
                    break;
                }
            }
            Message::Close(_) => break,
            Message::Pong(_) => {}
        }
    }

    if let Some(sid) = current_session_id {
        let _ = run_gpu(rt, move |g| Ok(g.delete_session(&sid))).await;
    }
}

async fn send_ws_err(
    sender: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    req_id: Option<serde_json::Value>,
    msg: String,
) -> Result<(), ()> {
    let mut v = serde_json::json!({
        "type": "error",
        "error": msg,
    });
    if let Some(id) = req_id {
        v["id"] = id;
    }
    sender
        .send(Message::Text(v.to_string()))
        .await
        .map_err(|_| ())
}

fn decode_b64_image(s: &str) -> Result<Vec<u8>, String> {
    let clean = match s.find(";base64,") {
        Some(idx) if s.starts_with("data:") => &s[idx + 8..],
        _ => s,
    };
    STANDARD
        .decode(clean.trim())
        .map_err(|e| format!("Invalid base64 image: {e}"))
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            env::var("RUST_LOG").unwrap_or_else(|_| "sam31_halo=info,tower_http=info".to_string()),
        )
        .init();

    let model_dir = PathBuf::from(env::var("HALO_MODEL_DIR").unwrap_or_else(|_| "/models".to_string()));
    let vision_file = env::var("HALO_VISION_MODEL")
        .unwrap_or_else(|_| "sam3.1_vision_w4a4_convrot.safetensors".to_string());
    let port: u16 = env::var("HALO_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8080);
    let max_sessions: usize = env::var("HALO_MAX_SESSIONS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let enable_pcs = env::var("HALO_ENABLE_PCS")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true);

    info!(
        "Loading SAM 3.1 Halo engine (model_dir={}, vision={}, pcs={}, max_sessions={})",
        model_dir.display(),
        vision_file,
        enable_pcs,
        max_sessions
    );

    let runtime = GpuRuntime::load(&model_dir, &vision_file, enable_pcs, max_sessions)
        .unwrap_or_else(|e| {
            error!("Engine startup failed: {e}");
            std::process::exit(1);
        });
    let shared: SharedRuntime = Arc::new(Mutex::new(runtime));

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/sessions", post(create_session))
        .route("/v1/sessions/:id", delete(delete_session))
        .route("/v1/sessions/:id/segment", post(segment_session))
        .route("/v1/sessions/:id/detect", post(detect_session))
        .route("/v1/segment", post(segment_oneshot))
        .route("/v1/detect", post(detect_oneshot))
        .route("/v1/ws", get(ws_handler))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(cors)
        .with_state(shared);

    let addr = SocketAddr::from(([0, 0, 0, 0], port));
    info!("Listening on http://{addr}");
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .expect("Failed to bind TCP listener");
    axum::serve(listener, app).await.expect("HTTP server failed");
}
