package com.zigma.node

import android.Manifest
import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.os.BatteryManager
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import kotlinx.coroutines.delay
import java.net.Inet4Address
import java.net.NetworkInterface

class MainActivity : ComponentActivity() {

    private val requestNotifPerm =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        if (Build.VERSION.SDK_INT >= 33 &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS)
            != PackageManager.PERMISSION_GRANTED
        ) {
            requestNotifPerm.launch(Manifest.permission.POST_NOTIFICATIONS)
        }

        val prefs = getSharedPreferences("zigma_node_prefs", Context.MODE_PRIVATE)

        setContent {
            val zigmaDark = darkColorScheme(
                primary = Color(0xFF38BDF8),
                onPrimary = Color(0xFF0B1120),
                background = Color(0xFF0E1117),
                onBackground = Color(0xFFF8FAFC),
                surface = Color(0xFF161B22),
                onSurface = Color(0xFFF8FAFC),
                surfaceVariant = Color(0xFF1F2937),
                onSurfaceVariant = Color(0xFFCBD5E1),
                outline = Color(0xFF64748B),
            )
            MaterialTheme(colorScheme = zigmaDark) {
                Surface(
                    modifier = Modifier.fillMaxSize(),
                    color = zigmaDark.background,
                    contentColor = zigmaDark.onBackground,
                ) {
                    ZigmaNodeScreen(
                        initialNodeId = prefs.getString(
                            "node_id",
                            "android-${Build.MODEL.lowercase().replace(" ", "-")}",
                        ) ?: "android-node",
                        initialListen = prefs.getString("listen_addr", "0.0.0.0:50051") ?: "0.0.0.0:50051",
                        initialToken = prefs.getString("auth_token", "") ?: "",
                        initialThreads = prefs.getInt("threads", 4),
                        initialRequireCharging = prefs.getBoolean("require_charging", false),
                        onStart = { nodeId, listenAddr, token, threads, reqCharging ->
                            prefs.edit()
                                .putString("node_id", nodeId)
                                .putString("listen_addr", listenAddr)
                                .putString("auth_token", token)
                                .putInt("threads", threads)
                                .putBoolean("require_charging", reqCharging)
                                .apply()
                            val intent = Intent(this, ZigmaNodeService::class.java).apply {
                                action = ZigmaNodeService.ACTION_START
                                putExtra(ZigmaNodeService.EXTRA_NODE_ID, nodeId)
                                putExtra(ZigmaNodeService.EXTRA_LISTEN_ADDR, listenAddr)
                                putExtra(ZigmaNodeService.EXTRA_AUTH_TOKEN, token)
                                putExtra(ZigmaNodeService.EXTRA_THREADS, threads)
                                putExtra(ZigmaNodeService.EXTRA_REQUIRE_CHARGING, reqCharging)
                            }
                            ContextCompat.startForegroundService(this, intent)
                        },
                        onStop = {
                            val intent = Intent(this, ZigmaNodeService::class.java).apply {
                                action = ZigmaNodeService.ACTION_STOP
                            }
                            startService(intent)
                        },
                        readDeviceTelemetry = { readTelemetry() },
                    )
                }
            }
        }
    }

    private fun readTelemetry(): DeviceTelemetry {
        val am = getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mi = ActivityManager.MemoryInfo()
        am.getMemoryInfo(mi)
        val totalMb = (mi.totalMem / (1024L * 1024L)).toInt()
        val availMb = (mi.availMem / (1024L * 1024L)).toInt()

        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        val thermalLabel = when (pm.currentThermalStatus) {
            PowerManager.THERMAL_STATUS_NONE -> "Cool"
            PowerManager.THERMAL_STATUS_LIGHT -> "Warm"
            PowerManager.THERMAL_STATUS_MODERATE -> "Moderate"
            PowerManager.THERMAL_STATUS_SEVERE -> "Severe (Paused)"
            else -> "Critical"
        }

        val batt = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val level = batt?.getIntExtra(BatteryManager.EXTRA_LEVEL, 100) ?: 100
        val scale = batt?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
        val pct = (level * 100) / scale.coerceAtLeast(1)
        val tempC = (batt?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 300) ?: 300) / 10.0

        return DeviceTelemetry(
            lanIp = detectLanIpv4(),
            totalRamMb = totalMb,
            availRamMb = availMb,
            batteryPct = pct,
            tempC = tempC,
            thermalLabel = thermalLabel,
        )
    }

    private fun detectLanIpv4(): String {
        return try {
            NetworkInterface.getNetworkInterfaces().toList()
                .flatMap { it.inetAddresses.toList() }
                .firstOrNull { !it.isLoopbackAddress && it is Inet4Address }
                ?.hostAddress ?: "127.0.0.1"
        } catch (_: Exception) {
            "127.0.0.1"
        }
    }
}

data class DeviceTelemetry(
    val lanIp: String = "127.0.0.1",
    val totalRamMb: Int = 0,
    val availRamMb: Int = 0,
    val batteryPct: Int = 100,
    val tempC: Double = 30.0,
    val thermalLabel: String = "Cool",
)

@Composable
private fun ZigmaNodeScreen(
    initialNodeId: String,
    initialListen: String,
    initialToken: String,
    initialThreads: Int,
    initialRequireCharging: Boolean,
    onStart: (String, String, String, Int, Boolean) -> Unit,
    onStop: () -> Unit,
    readDeviceTelemetry: () -> DeviceTelemetry,
) {
    var nodeId by remember { mutableStateOf(initialNodeId) }
    var listenAddr by remember { mutableStateOf(initialListen) }
    var authToken by remember { mutableStateOf(initialToken) }
    var threads by remember { mutableStateOf(initialThreads.toFloat()) }
    var requireCharging by remember { mutableStateOf(initialRequireCharging) }
    var status by remember { mutableStateOf(WorkerStatus()) }
    var telemetry by remember { mutableStateOf(DeviceTelemetry()) }

    LaunchedEffect(Unit) {
        while (true) {
            status = NativeBridge.getStatus()
            telemetry = readDeviceTelemetry()
            delay(1000L)
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(20.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        Spacer(Modifier.height(18.dp))
        Text(
            text = "ZIGMA NODE",
            style = MaterialTheme.typography.headlineMedium,
            fontWeight = FontWeight.Bold,
            color = Color(0xFF7DD3FC),
        )
        Text(
            text = "${Build.MODEL} • ${Runtime.getRuntime().availableProcessors()} ARM64 cores • ${telemetry.totalRamMb / 1024} GB RAM",
            style = MaterialTheme.typography.bodyMedium,
            color = Color(0xFFCBD5E1),
        )

        Card(
            colors = CardDefaults.cardColors(
                containerColor = Color(0xFF161B22),
                contentColor = Color(0xFFF8FAFC),
            ),
            modifier = Modifier.fillMaxWidth(),
        ) {
            Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                val badgeColor = when {
                    status.running && status.thermalPaused -> Color(0xFFFBBF24)
                    status.running -> Color(0xFF4ADE80)
                    else -> Color(0xFFCBD5E1)
                }
                val badgeText = when {
                    status.running && status.thermalPaused -> "PAUSED (THERMAL / BATTERY)"
                    status.running -> "ONLINE • ${status.uptimeSecs}s"
                    else -> "OFFLINE"
                }
                Text(badgeText, color = badgeColor, fontWeight = FontWeight.Bold)
                Text("LAN Endpoint:  http://${telemetry.lanIp}:50051", fontFamily = FontFamily.Monospace, color = Color(0xFFF8FAFC))
                Text("USB Tunnel:    adb forward tcp:50052 tcp:50051", fontFamily = FontFamily.Monospace, color = Color(0xFF7DD3FC))
                Text("Backend:       ${status.backend}", color = Color(0xFFE2E8F0))
                Text("RAM Budget:    ${status.vramBudgetMb} MB (Avail ${telemetry.availRamMb} MB)", color = Color(0xFFE2E8F0))
                Text("Thermal:       ${telemetry.thermalLabel} (${String.format("%.1f", telemetry.tempC)}°C • ${telemetry.batteryPct}%)", color = Color(0xFFE2E8F0))
                status.lastError?.let { err ->
                    Text("Error: $err", color = Color(0xFFFCA5A5))
                }
            }
        }

        OutlinedTextField(
            value = nodeId,
            onValueChange = { nodeId = it },
            label = { Text("Node ID") },
            singleLine = true,
            enabled = !status.running,
            modifier = Modifier.fillMaxWidth(),
        )
        OutlinedTextField(
            value = listenAddr,
            onValueChange = { listenAddr = it },
            label = { Text("Listen Address") },
            singleLine = true,
            enabled = !status.running,
            modifier = Modifier.fillMaxWidth(),
        )
        OutlinedTextField(
            value = authToken,
            onValueChange = { authToken = it },
            label = { Text("RPC Auth Token (optional)") },
            singleLine = true,
            enabled = !status.running,
            visualTransformation = PasswordVisualTransformation(),
            modifier = Modifier.fillMaxWidth(),
        )

        Column {
            Text("Worker Threads: ${threads.toInt()}")
            Slider(
                value = threads,
                onValueChange = { threads = it },
                valueRange = 1f..8f,
                steps = 6,
                enabled = !status.running,
            )
        }

        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
            modifier = Modifier.fillMaxWidth(),
        ) {
            Text("Require charging (auto-pause on battery)")
            Switch(
                checked = requireCharging,
                onCheckedChange = { requireCharging = it },
                enabled = !status.running,
            )
        }

        Button(
            onClick = {
                if (status.running) {
                    onStop()
                } else {
                    onStart(nodeId.trim(), listenAddr.trim(), authToken.trim(), threads.toInt(), requireCharging)
                }
            },
            colors = ButtonDefaults.buttonColors(
                containerColor = if (status.running) Color(0xFFDC2626) else Color(0xFF0284C7),
            ),
            modifier = Modifier
                .fillMaxWidth()
                .height(54.dp),
        ) {
            Text(
                if (status.running) "STOP ZIGMA NODE" else "START ZIGMA NODE",
                fontWeight = FontWeight.Bold,
            )
        }
    }
}
