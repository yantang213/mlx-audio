"use client"

import { useEffect, useRef, useState } from "react"
import Link from "next/link"
import { ArrowLeft, ChevronDown, Loader2, Mic, MicOff, RotateCcw } from "lucide-react"
import { LayoutWrapper } from "@/components/layout-wrapper"

function apiBaseUrl() {
  if (process.env.NEXT_PUBLIC_API_BASE_URL) return process.env.NEXT_PUBLIC_API_BASE_URL
  if (typeof window !== "undefined") return `${window.location.protocol}//${window.location.hostname}`
  return "http://localhost"
}

const API_PORT = process.env.NEXT_PUBLIC_API_PORT || "8000"
const DEFAULT_MODEL = "models/nemotron-3.5-asr-streaming-0.6b-8bit"

type RecorderState = "idle" | "recording" | "transcribing"

function supportedMimeType() {
  const candidates = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/mp4",
    "audio/mpeg",
  ]

  if (typeof MediaRecorder === "undefined") return ""
  return candidates.find((type) => MediaRecorder.isTypeSupported(type)) || ""
}

function extensionForMimeType(mimeType: string) {
  if (mimeType.includes("mp4")) return "m4a"
  if (mimeType.includes("mpeg")) return "mp3"
  return "webm"
}

function formatDuration(seconds: number) {
  const mins = Math.floor(seconds / 60)
  const secs = seconds % 60
  return `${mins}:${secs.toString().padStart(2, "0")}`
}

export default function RecordTranscribePage() {
  const [recorderState, setRecorderState] = useState<RecorderState>("idle")
  const [selectedModel, setSelectedModel] = useState(DEFAULT_MODEL)
  const [language, setLanguage] = useState("auto")
  const [maxTokens, setMaxTokens] = useState(1024)
  const [transcript, setTranscript] = useState("")
  const [error, setError] = useState<string | null>(null)
  const [audioUrl, setAudioUrl] = useState<string | null>(null)
  const [elapsedSeconds, setElapsedSeconds] = useState(0)

  const recorderRef = useRef<MediaRecorder | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const chunksRef = useRef<BlobPart[]>([])
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null)

  useEffect(() => {
    return () => {
      cleanupRecording()
      if (audioUrl) URL.revokeObjectURL(audioUrl)
    }
  }, [audioUrl])

  const cleanupRecording = () => {
    if (timerRef.current) {
      clearInterval(timerRef.current)
      timerRef.current = null
    }

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop())
      streamRef.current = null
    }
  }

  const transcribeBlob = async (blob: Blob, mimeType: string) => {
    setRecorderState("transcribing")
    setError(null)
    setTranscript("")

    const ext = extensionForMimeType(mimeType)
    const formData = new FormData()
    formData.append("file", blob, `recording.${ext}`)
    formData.append("model", selectedModel)
    formData.append("response_format", "json")
    formData.append("max_tokens", maxTokens.toString())

    formData.append("language", language)

    try {
      const response = await fetch(`${apiBaseUrl()}:${API_PORT}/v1/audio/transcriptions`, {
        method: "POST",
        body: formData,
      })

      if (!response.ok) {
        const body = await response.text()
        throw new Error(body || `Request failed with ${response.status}`)
      }

      const data = await response.json()
      setTranscript((data.text || "").trim())
    } catch (err) {
      setError(err instanceof Error ? err.message : "Transcription failed")
    } finally {
      setRecorderState("idle")
    }
  }

  const startRecording = async () => {
    setError(null)
    setTranscript("")
    setElapsedSeconds(0)

    if (audioUrl) {
      URL.revokeObjectURL(audioUrl)
      setAudioUrl(null)
    }

    if (typeof MediaRecorder === "undefined") {
      setError("MediaRecorder is not available in this browser.")
      return
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      })

      const mimeType = supportedMimeType()
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream)

      chunksRef.current = []
      streamRef.current = stream
      recorderRef.current = recorder

      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          chunksRef.current.push(event.data)
        }
      }

      recorder.onstop = () => {
        cleanupRecording()
        const blobType = recorder.mimeType || mimeType || "audio/webm"
        const blob = new Blob(chunksRef.current, { type: blobType })
        const url = URL.createObjectURL(blob)
        setAudioUrl(url)
        transcribeBlob(blob, blobType)
      }

      recorder.start()
      setRecorderState("recording")
      timerRef.current = setInterval(() => {
        setElapsedSeconds((value) => value + 1)
      }, 1000)
    } catch (err) {
      cleanupRecording()
      setRecorderState("idle")
      setError(err instanceof Error ? err.message : "Microphone access failed")
    }
  }

  const stopRecording = () => {
    if (recorderRef.current && recorderRef.current.state !== "inactive") {
      recorderRef.current.stop()
    }
  }

  const reset = () => {
    setTranscript("")
    setError(null)
    setElapsedSeconds(0)
    if (audioUrl) {
      URL.revokeObjectURL(audioUrl)
      setAudioUrl(null)
    }
  }

  const isBusy = recorderState === "recording" || recorderState === "transcribing"

  return (
    <LayoutWrapper activeTab="audio" activePage="speech-to-text">
      <div className="flex-1 overflow-auto p-6">
        <div className="mb-6 flex items-center">
          <Link href="/speech-to-text">
            <button className="mr-4 rounded-full p-1 hover:bg-gray-100 dark:hover:bg-gray-800">
              <ArrowLeft className="h-5 w-5" />
            </button>
          </Link>
          <div>
            <h1 className="text-2xl font-bold">Record transcription</h1>
            <p className="mt-1 text-gray-500 dark:text-gray-400">
              Nemotron ASR record-then-transcribe
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-[360px_1fr]">
          <div className="rounded-lg border border-gray-200 bg-white p-6 dark:border-gray-700 dark:bg-gray-800">
            <div className="mb-6 flex items-center justify-between">
              <h2 className="text-lg font-semibold">Recorder</h2>
              <span className="font-mono text-sm text-gray-500 dark:text-gray-400">
                {formatDuration(elapsedSeconds)}
              </span>
            </div>

            <div className="space-y-5">
              <div>
                <label className="mb-2 block text-sm font-medium">Language</label>
                <div className="relative">
                  <select
                    value={language}
                    onChange={(event) => setLanguage(event.target.value)}
                    disabled={isBusy}
                    className="w-full appearance-none rounded-lg border border-gray-200 bg-white px-4 py-2.5 pr-10 focus:outline-none focus:ring-2 focus:ring-sky-500 disabled:cursor-not-allowed disabled:opacity-50 dark:border-gray-700 dark:bg-gray-800"
                  >
                    <option value="auto">Auto detect</option>
                    <option value="en-US">English (US)</option>
                    <option value="zh-CN">Chinese (Mainland)</option>
                    <option value="ja-JP">Japanese</option>
                    <option value="ko-KR">Korean</option>
                    <option value="es-ES">Spanish</option>
                    <option value="fr-FR">French</option>
                    <option value="de-DE">German</option>
                  </select>
                  <ChevronDown className="pointer-events-none absolute right-3 top-3 h-5 w-5 text-gray-400" />
                </div>
              </div>

              <div>
                <label className="mb-2 block text-sm font-medium">Model</label>
                <input
                  value={selectedModel}
                  onChange={(event) => setSelectedModel(event.target.value)}
                  disabled={isBusy}
                  className="w-full rounded-lg border border-gray-200 bg-white px-4 py-2.5 focus:outline-none focus:ring-2 focus:ring-sky-500 disabled:cursor-not-allowed disabled:opacity-50 dark:border-gray-700 dark:bg-gray-800"
                />
              </div>

              <div>
                <div className="mb-2 flex items-center justify-between">
                  <label className="block text-sm font-medium">Max tokens</label>
                  <span className="text-sm text-gray-500 dark:text-gray-400">{maxTokens}</span>
                </div>
                <input
                  type="range"
                  min={64}
                  max={8192}
                  step={64}
                  value={maxTokens}
                  onChange={(event) => setMaxTokens(Number(event.target.value))}
                  disabled={isBusy}
                  className="h-2 w-full cursor-pointer appearance-none rounded-lg bg-gray-200 accent-sky-500 disabled:cursor-not-allowed disabled:opacity-50 dark:bg-gray-700"
                />
              </div>

              <div className="pt-2">
                {recorderState === "recording" ? (
                  <button
                    onClick={stopRecording}
                    className="flex w-full items-center justify-center gap-2 rounded-lg bg-red-500 px-6 py-3 text-white transition-colors hover:bg-red-600"
                  >
                    <MicOff className="h-5 w-5" />
                    <span>Stop</span>
                  </button>
                ) : (
                  <button
                    onClick={startRecording}
                    disabled={recorderState === "transcribing"}
                    className="flex w-full items-center justify-center gap-2 rounded-lg bg-sky-500 px-6 py-3 text-white transition-colors hover:bg-sky-600 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    {recorderState === "transcribing" ? (
                      <Loader2 className="h-5 w-5 animate-spin" />
                    ) : (
                      <Mic className="h-5 w-5" />
                    )}
                    <span>{recorderState === "transcribing" ? "Transcribing" : "Start"}</span>
                  </button>
                )}
              </div>

              <button
                onClick={reset}
                disabled={isBusy}
                className="flex w-full items-center justify-center gap-2 rounded-lg border border-gray-200 px-6 py-3 text-gray-700 transition-colors hover:bg-gray-50 disabled:cursor-not-allowed disabled:opacity-50 dark:border-gray-700 dark:text-gray-200 dark:hover:bg-gray-700"
              >
                <RotateCcw className="h-5 w-5" />
                <span>Reset</span>
              </button>

              {audioUrl && (
                <audio controls src={audioUrl} className="w-full" />
              )}

              {error && (
                <div className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-600 dark:border-red-800 dark:bg-red-900/20 dark:text-red-400">
                  {error}
                </div>
              )}
            </div>
          </div>

          <div className="flex min-h-[520px] flex-col rounded-lg border border-gray-200 bg-white p-6 dark:border-gray-700 dark:bg-gray-800">
            <div className="mb-4 flex items-center justify-between">
              <h2 className="text-lg font-semibold">Transcript</h2>
              {recorderState === "transcribing" && (
                <div className="flex items-center gap-2 text-sm text-sky-500">
                  <Loader2 className="h-4 w-4 animate-spin" />
                  <span>Running ASR</span>
                </div>
              )}
            </div>

            <div className="flex-1 rounded-lg border border-gray-200 bg-gray-50 p-4 dark:border-gray-700 dark:bg-gray-900">
              {transcript ? (
                <p className="whitespace-pre-wrap leading-7 text-gray-800 dark:text-gray-200">
                  {transcript}
                </p>
              ) : (
                <div className="flex h-full items-center justify-center text-center text-gray-500 dark:text-gray-400">
                  {recorderState === "recording"
                    ? "Recording"
                    : recorderState === "transcribing"
                      ? "Transcribing"
                      : "No transcript"}
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </LayoutWrapper>
  )
}
