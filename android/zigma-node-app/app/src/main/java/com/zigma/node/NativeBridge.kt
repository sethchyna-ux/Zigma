package com.zigma.node

import org.json.JSONObject

data class WorkerStatus(
    val running: Boolean = false,
    val thermalPaused: Boolean = false,
    val nodeId: String = "",
    val listenAddr: String = "",
    val backend: String = "idle",
    val vramBudgetMb: Long = 0,
    val uptimeSecs: Long = 0,
    val lastError: String? = null,
)

object NativeBridge {
    init {
        System.loadLibrary("zigma_node_android")
    }

    external fun nativeStartWorker(
        nodeId: String,
        listenAddr: String,
        authToken: String,
        vramBudgetMb: Int,
        workerThreads: Int,
    ): Boolean

    external fun nativeStopWorker()

    external fun nativeSetThermalPaused(paused: Boolean)

    external fun nativeGetStatusJson(): String

    fun getStatus(): WorkerStatus {
        return try {
            val raw = nativeGetStatusJson()
            val obj = JSONObject(raw)
            WorkerStatus(
                running = obj.optBoolean("running", false),
                thermalPaused = obj.optBoolean("thermal_paused", false),
                nodeId = obj.optString("node_id", ""),
                listenAddr = obj.optString("listen_addr", ""),
                backend = obj.optString("backend", "idle"),
                vramBudgetMb = obj.optLong("vram_budget_mb", 0L),
                uptimeSecs = obj.optLong("uptime_secs", 0L),
                lastError = if (obj.isNull("last_error")) null else obj.optString("last_error"),
            )
        } catch (e: Exception) {
            WorkerStatus(lastError = "Status parse error: ${e.message}")
        }
    }
}
