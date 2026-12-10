package com.zigma.node

import android.app.ActivityManager
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.net.wifi.WifiManager
import android.os.BatteryManager
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import androidx.core.app.NotificationCompat

class ZigmaNodeService : Service() {

    companion object {
        const val ACTION_START = "com.zigma.node.ACTION_START"
        const val ACTION_STOP = "com.zigma.node.ACTION_STOP"
        const val EXTRA_NODE_ID = "node_id"
        const val EXTRA_LISTEN_ADDR = "listen_addr"
        const val EXTRA_AUTH_TOKEN = "auth_token"
        const val EXTRA_THREADS = "threads"
        const val EXTRA_REQUIRE_CHARGING = "require_charging"

        private const val CHANNEL_ID = "zigma_node_worker"
        private const val NOTIF_ID = 1001
    }

    private var wakeLock: PowerManager.WakeLock? = null
    private var wifiLock: WifiManager.WifiLock? = null
    private var requireCharging = false
    private val handler = Handler(Looper.getMainLooper())

    private val governorTick = object : Runnable {
        override fun run() {
            val status = NativeBridge.getStatus()
            if (!status.running) return

            val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
            val thermalStatus = pm.currentThermalStatus
            val battery = readBatteryState()
            val shouldPause = thermalStatus >= PowerManager.THERMAL_STATUS_SEVERE ||
                (requireCharging && !battery.charging) ||
                battery.levelPct < 25

            NativeBridge.nativeSetThermalPaused(shouldPause)

            val stateText = when {
                shouldPause -> "Governor paused (${battery.tempC}°C · ${battery.levelPct}%)"
                else -> "${status.listenAddr} · ${battery.tempC}°C · ${battery.levelPct}%"
            }
            val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
            nm.notify(NOTIF_ID, buildNotification(stateText))

            handler.postDelayed(this, 5000L)
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        ensureNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                stopWorkerAndSelf()
                return START_NOT_STICKY
            }
            ACTION_START, null -> {
                val nodeId = intent?.getStringExtra(EXTRA_NODE_ID) ?: "android-${Build.MODEL.replace(" ", "-")}"
                val listenAddr = intent?.getStringExtra(EXTRA_LISTEN_ADDR) ?: "0.0.0.0:50051"
                val authToken = intent?.getStringExtra(EXTRA_AUTH_TOKEN) ?: ""
                val threads = intent?.getIntExtra(EXTRA_THREADS, 4) ?: 4
                requireCharging = intent?.getBooleanExtra(EXTRA_REQUIRE_CHARGING, false) ?: false

                startForeground(NOTIF_ID, buildNotification("Starting gRPC worker on $listenAddr…"))
                acquireLocks()

                val budgetMb = computeSafeMemoryBudgetMb()
                val ok = NativeBridge.nativeStartWorker(
                    nodeId = nodeId,
                    listenAddr = listenAddr,
                    authToken = authToken,
                    vramBudgetMb = budgetMb,
                    workerThreads = threads,
                )
                if (!ok) {
                    stopWorkerAndSelf()
                    return START_NOT_STICKY
                }
                handler.removeCallbacks(governorTick)
                handler.post(governorTick)
            }
        }
        return START_STICKY
    }

    override fun onDestroy() {
        handler.removeCallbacks(governorTick)
        NativeBridge.nativeStopWorker()
        releaseLocks()
        super.onDestroy()
    }

    private fun stopWorkerAndSelf() {
        handler.removeCallbacks(governorTick)
        NativeBridge.nativeStopWorker()
        releaseLocks()
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    private fun computeSafeMemoryBudgetMb(): Int {
        val am = getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val info = ActivityManager.MemoryInfo()
        am.getMemoryInfo(info)
        val totalMb = (info.totalMem / (1024L * 1024L)).toInt()
        // Reserve >=55% of system RAM for Android to stay well below LMK.
        return (totalMb * 45 / 100).coerceIn(512, 8192)
    }

    private data class BatteryInfo(val levelPct: Int, val charging: Boolean, val tempC: String)

    private fun readBatteryState(): BatteryInfo {
        val intent = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val level = intent?.getIntExtra(BatteryManager.EXTRA_LEVEL, 100) ?: 100
        val scale = intent?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
        val pct = ((level * 100) / scale.coerceAtLeast(1)).coerceIn(0, 100)
        val status = intent?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1
        val charging = status == BatteryManager.BATTERY_STATUS_CHARGING ||
            status == BatteryManager.BATTERY_STATUS_FULL
        val tenthsC = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 300) ?: 300
        return BatteryInfo(pct, charging, String.format("%.1f", tenthsC / 10.0))
    }

    private fun acquireLocks() {
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        if (wakeLock == null) {
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "ZigmaNode::WorkerWakeLock")
                .apply { setReferenceCounted(false); acquire() }
        }
        val wm = applicationContext.getSystemService(Context.WIFI_SERVICE) as WifiManager
        if (wifiLock == null) {
            @Suppress("DEPRECATION")
            wifiLock = wm.createWifiLock(WifiManager.WIFI_MODE_FULL_HIGH_PERF, "ZigmaNode::WifiLock")
                .apply { setReferenceCounted(false); acquire() }
        }
    }

    private fun releaseLocks() {
        wakeLock?.let { if (it.isHeld) it.release() }
        wakeLock = null
        wifiLock?.let { if (it.isHeld) it.release() }
        wifiLock = null
    }

    private fun ensureNotificationChannel() {
        val channel = NotificationChannel(
            CHANNEL_ID,
            "Zigma Compute Node",
            NotificationManager.IMPORTANCE_LOW,
        )
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        nm.createNotificationChannel(channel)
    }

    private fun buildNotification(text: String): Notification {
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE,
        )
        val stopIntent = PendingIntent.getService(
            this,
            1,
            Intent(this, ZigmaNodeService::class.java).apply { action = ACTION_STOP },
            PendingIntent.FLAG_IMMUTABLE,
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("Zigma Compute Node")
            .setContentText(text)
            .setSmallIcon(android.R.drawable.stat_sys_data_bluetooth)
            .setOngoing(true)
            .setContentIntent(openIntent)
            .addAction(android.R.drawable.ic_media_pause, "Stop", stopIntent)
            .build()
    }
}
