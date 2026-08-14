package com.armmoe.demo

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.viewModels
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ExpandMore
import androidx.compose.material.icons.filled.Send
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.io.File

class MainActivity : ComponentActivity() {
    private val viewModel: ModelViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            LaunchedEffect(Unit) {
                viewModel.setModels(viewModel.discoverModels())
            }
            GimmeMoEApp(viewModel.state, viewModel)
        }
    }
}

private val Ink = Color(0xfff4f7ff)
private val Muted = Color(0xff8791a8)
private val Background = Color(0xff09070d)
private val SurfaceColor = Color(0xff15121b)
private val UserBubble = Color(0xff101a27)
private val Cyan = Color(0xff00e5ff)
private val CyanSoft = Color(0xff7bf3ff)
private val Magenta = Color(0xffff0a8a)
private val MagentaSoft = Color(0xffff72bd)
private val Warm = Color(0xffffc247)

@Composable
private fun GimmeMoEApp(state: TelemetryState, viewModel: ModelViewModel) {
    val listState = rememberLazyListState()
    LaunchedEffect(state.messages.size, state.messages.lastOrNull()?.text) {
        if (state.messages.isNotEmpty()) listState.animateScrollToItem(state.messages.lastIndex)
    }

    Scaffold(
        containerColor = Background,
        contentWindowInsets = androidx.compose.foundation.layout.WindowInsets(0, 0, 0, 0),
        topBar = {
            ModelTopBar(state, viewModel)
        },
        bottomBar = {
            Composer(state, viewModel)
        }
    ) { padding ->
        Column(
            modifier = Modifier.fillMaxSize().padding(padding),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            LazyColumn(
                state = listState,
                modifier = Modifier.weight(1f).fillMaxWidth(),
                contentPadding = androidx.compose.foundation.layout.PaddingValues(horizontal = 16.dp, vertical = 18.dp),
                verticalArrangement = Arrangement.spacedBy(14.dp)
            ) {
                if (state.messages.isEmpty()) {
                    item { EmptyConversation(state) }
                }
                items(state.messages) { message -> MessageBubble(message) }
            }
            LiveStatus(state)
        }
    }
}

@Composable
@OptIn(ExperimentalMaterial3Api::class)
private fun ModelTopBar(state: TelemetryState, viewModel: ModelViewModel) {
    var expanded by remember { mutableStateOf(false) }
    Surface(color = Background, modifier = Modifier.statusBarsPadding()) {
        TopAppBar(
            title = {
                Column {
                    Row(verticalAlignment = Alignment.Bottom) {
                        Text("GIMME", color = Ink, fontSize = 22.sp, fontWeight = FontWeight.Black, fontFamily = FontFamily.Monospace)
                        Text("MoE", color = Magenta, fontSize = 22.sp, fontWeight = FontWeight.Black, fontFamily = FontFamily.Monospace)
                    }
                    Text("ARM / ON-DEVICE MOE RUNTIME", color = Cyan, fontSize = 9.sp, fontWeight = FontWeight.Bold, fontFamily = FontFamily.Monospace, maxLines = 1)
                }
            },
            actions = {
                Box {
                    IconButton(onClick = { expanded = true }, enabled = state.modelPaths.isNotEmpty()) {
                        Icon(Icons.Default.ExpandMore, contentDescription = "Choose model", tint = Cyan)
                    }
                    DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
                        state.modelPaths.forEach { path ->
                            DropdownMenuItem(
                                text = { Text(File(path).name, maxLines = 1) },
                                onClick = {
                                    viewModel.setModel(path)
                                    expanded = false
                                }
                            )
                        }
                    }
                }
            },
            colors = TopAppBarDefaults.topAppBarColors(containerColor = Background)
        )
        Box(Modifier.fillMaxWidth().height(2.dp).background(Magenta))
    }
}

@Composable
private fun EmptyConversation(state: TelemetryState) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(top = 42.dp)
            .clip(RoundedCornerShape(10.dp))
            .background(SurfaceColor)
            .border(1.dp, Magenta.copy(alpha = 0.75f), RoundedCornerShape(10.dp))
            .padding(horizontal = 20.dp, vertical = 24.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Text("GIMME MOE", color = Cyan, fontSize = 28.sp, fontWeight = FontWeight.Black, fontFamily = FontFamily.Monospace)
        Text("LOCAL INTELLIGENCE / ARM64", color = MagentaSoft, fontSize = 10.sp, fontWeight = FontWeight.Bold, fontFamily = FontFamily.Monospace)
        Spacer(Modifier.height(4.dp))
        Text("Ask anything", color = Ink, fontSize = 19.sp, fontWeight = FontWeight.SemiBold)
        Text(
            if (state.modelPath.isEmpty()) "Choose a model to begin" else "Your private MoE assistant is ready",
            color = Muted,
            fontSize = 14.sp
        )
    }
}

@Composable
private fun MessageBubble(message: ChatMessage) {
    val isUser = message.role == MessageRole.USER
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = if (isUser) Arrangement.End else Arrangement.Start
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth(if (isUser) 0.86f else 0.94f)
                .clip(RoundedCornerShape(16.dp))
                .background(if (isUser) UserBubble else SurfaceColor)
                .border(1.dp, if (isUser) Cyan.copy(alpha = 0.65f) else Magenta.copy(alpha = 0.62f), RoundedCornerShape(16.dp))
                .padding(horizontal = 15.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(5.dp)
        ) {
            Text(if (isUser) "YOU" else "GIMMEMOE", color = if (isUser) CyanSoft else MagentaSoft, fontSize = 10.sp, fontWeight = FontWeight.Bold, fontFamily = FontFamily.Monospace)
            if (message.text.isEmpty() && message.streaming) {
                WaitingDots()
            } else {
                Text(message.text, color = Ink, fontSize = 16.sp, lineHeight = 23.sp)
            }
        }
    }
}

@Composable
private fun WaitingDots() {
    val transition = rememberInfiniteTransition(label = "waiting-dots")
    Row(horizontalArrangement = Arrangement.spacedBy(4.dp), verticalAlignment = Alignment.CenterVertically) {
        repeat(3) { index ->
            val alpha by transition.animateFloat(
                initialValue = 0.25f,
                targetValue = 1f,
                animationSpec = infiniteRepeatable(
                    animation = tween(500, delayMillis = index * 130),
                    repeatMode = RepeatMode.Reverse
                ),
                label = "waiting-dot-$index"
            )
            Box(
                modifier = Modifier.size(6.dp).clip(CircleShape).background(Cyan.copy(alpha = alpha))
            )
        }
    }
}

@Composable
private fun Composer(state: TelemetryState, viewModel: ModelViewModel) {
    Surface(color = Background, tonalElevation = 4.dp) {
        Row(
            modifier = Modifier.fillMaxWidth().navigationBarsPadding().imePadding().padding(horizontal = 12.dp, vertical = 8.dp),
            verticalAlignment = Alignment.Bottom,
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            OutlinedTextField(
                value = state.prompt,
                onValueChange = viewModel::setPrompt,
                modifier = Modifier.weight(1f),
                placeholder = { Text("Message GimmeMoE", color = Muted) },
                minLines = 1,
                maxLines = 5,
                shape = RoundedCornerShape(18.dp),
                colors = OutlinedTextFieldDefaults.colors(
                    focusedTextColor = Ink,
                    unfocusedTextColor = Ink,
                    focusedPlaceholderColor = Muted,
                    unfocusedPlaceholderColor = Muted,
                    focusedBorderColor = Cyan,
                    unfocusedBorderColor = Muted,
                    cursorColor = Cyan,
                    focusedContainerColor = SurfaceColor,
                    unfocusedContainerColor = SurfaceColor
                )
            )
            IconButton(
                onClick = { if (state.running) viewModel.stop() else viewModel.startGeneration() },
                enabled = state.running || (state.prompt.isNotBlank() && state.modelPath.isNotEmpty()),
                modifier = Modifier.size(50.dp).clip(CircleShape).background(if (state.running) Magenta else Cyan)
            ) {
                Icon(if (state.running) Icons.Default.Stop else Icons.Default.Send, contentDescription = if (state.running) "Stop" else "Send", tint = Background)
            }
        }
    }
}

@Composable
private fun LiveStatus(state: TelemetryState) {
    val cache = if (state.cacheUsedMb == "-" || state.cacheCapacityMb == "-") {
        "-"
    } else {
        "${formatGbFromMb(state.cacheUsedMb)} / ${formatGbFromMb(state.cacheCapacityMb)} GB"
    }
    val phase = if (!state.running && state.status !in setOf("Ready", "Thinking", "Loading model")) {
        state.status.uppercase()
    } else {
        state.phase.name
    }
    Column(modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 4.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            StatusValue("TOK/S", state.tokensPerSecond, Cyan)
            StatusValue("TTFT", if (state.ttftMs == "-") "-" else "${state.ttftMs} ms", Cyan)
            StatusValue("RAM", if (state.ramGb == "-") "-" else "${state.ramGb} GB", Cyan)
            StatusValue("READ", if (state.fileReadGb == "-") "-" else "${state.fileReadGb} GB", Cyan)
        }
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            StatusValue("CACHE HIT", state.cacheHitRate, MagentaSoft)
            StatusValue("CACHE", cache, MagentaSoft)
            StatusValue("I/O WAIT", state.ioPct, MagentaSoft)
            StatusValue("PHASE", phase, Magenta)
        }
    }
}

@Composable
private fun StatusValue(label: String, value: String, labelColor: Color) {
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Text(label, color = labelColor, fontSize = 9.sp, fontWeight = FontWeight.Bold, fontFamily = FontFamily.Monospace)
        Text(value, color = Ink, fontSize = 13.sp, fontWeight = FontWeight.SemiBold, fontFamily = FontFamily.Monospace)
    }
}

private fun formatGbFromMb(value: String): String {
    val mb = value.toDoubleOrNull() ?: return "-"
    return "%.1f".format(mb / 1024.0)
}

private fun modelTitle(state: TelemetryState): String {
    val name = File(state.modelPath).name
    return when {
        name.contains("Qwen3-30B-A3B", ignoreCase = true) -> "Qwen3 30B MoE · ${state.modelSize.ifEmpty { "18.6" }} GB"
        name.isNotEmpty() -> name
        else -> "Choose a model"
    }
}
