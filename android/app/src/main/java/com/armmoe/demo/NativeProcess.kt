package com.armmoe.demo

import android.content.Context
import android.util.Base64
import java.io.BufferedWriter
import java.io.File
import java.io.FileWriter
import java.io.IOException
import java.io.OutputStreamWriter
import java.nio.charset.StandardCharsets
import kotlin.concurrent.thread

class NativeProcess(private val context: Context) {
    private var process: Process? = null
    private var sessionInput: BufferedWriter? = null
    private var sessionLog: FileWriter? = null

    fun executableName(): String = "libarmmoe-cli.so"

    fun modelDirectory(): File = File(context.getExternalFilesDir(null), "models").apply { mkdirs() }

    fun models(): List<File> = modelDirectory()
        .listFiles { file -> file.isFile && file.extension.equals("gguf", ignoreCase = true) }
        ?.sortedBy { it.name }
        ?: emptyList()

    fun start(args: List<String>, onLine: (String) -> Unit, onExit: (Int) -> Unit) {
        stop()
        val executable = File(context.applicationInfo.nativeLibraryDir, executableName())
        val envPath = context.applicationInfo.nativeLibraryDir
        process = ProcessBuilder(listOf(executable.absolutePath) + args)
            .redirectErrorStream(true)
            .apply {
                environment()["LD_LIBRARY_PATH"] = envPath
                directory(context.filesDir)
            }
            .start()

        val active = process ?: return
        val stdoutThread = thread(name = "armmoe-stdout") {
            try {
                active.inputStream.bufferedReader().useLines { lines ->
                    lines.forEach(onLine)
                }
            } catch (_: IOException) {
                // Destroying a running child closes stdout and interrupts this reader.
            }
        }
        thread(name = "armmoe-wait") {
            val code = active.waitFor()
            stdoutThread.join()
            val shouldNotify = synchronized(this@NativeProcess) {
                if (process === active) {
                    process = null
                    true
                } else {
                    false
                }
            }
            if (shouldNotify) onExit(code)
        }
    }

    fun startChatSession(args: List<String>, onLine: (String) -> Unit, onExit: (Int) -> Unit) {
        stop()
        val executable = File(context.applicationInfo.nativeLibraryDir, executableName())
        val envPath = context.applicationInfo.nativeLibraryDir
        process = ProcessBuilder(listOf(executable.absolutePath) + args)
            .redirectErrorStream(true)
            .apply {
                environment()["LD_LIBRARY_PATH"] = envPath
                directory(context.filesDir)
            }
            .start()

        val active = process ?: return
        val logFile = File(context.filesDir, "persistent-chat-session.log")
        sessionLog?.close()
        logFile.delete()
        sessionLog = FileWriter(logFile, false)
        sessionInput = BufferedWriter(OutputStreamWriter(active.outputStream, StandardCharsets.UTF_8))
        val stdoutThread = thread(name = "armmoe-chat-stdout") {
            try {
                active.inputStream.bufferedReader().useLines { lines ->
                    lines.forEach { line ->
                        synchronized(this@NativeProcess) {
                            sessionLog?.apply {
                                write(line)
                                write(System.lineSeparator())
                                flush()
                            }
                        }
                        onLine(line)
                    }
                }
            } catch (_: IOException) {
                // Destroying a running child closes stdout and interrupts this reader.
            }
        }
        thread(name = "armmoe-chat-wait") {
            val code = active.waitFor()
            stdoutThread.join()
            val shouldNotify = synchronized(this@NativeProcess) {
                if (process === active) {
                    process = null
                    sessionInput = null
                    sessionLog?.close()
                    sessionLog = null
                    true
                } else {
                    false
                }
            }
            if (shouldNotify) onExit(code)
        }
    }

    fun isChatSessionAlive(): Boolean = synchronized(this) {
        process?.isAlive == true && sessionInput != null
    }

    fun sendUserMessage(text: String): Boolean = synchronized(this) {
        val writer = sessionInput ?: return false
        val encoded = Base64.encodeToString(text.toByteArray(StandardCharsets.UTF_8), Base64.NO_WRAP)
        writer.write("USER $encoded")
        writer.newLine()
        writer.flush()
        true
    }

    fun resetChatSession(): Boolean = synchronized(this) {
        val writer = sessionInput ?: return false
        writer.write("RESET")
        writer.newLine()
        writer.flush()
        true
    }

    fun stop() {
        synchronized(this) {
            try {
                sessionInput?.close()
            } catch (_: IOException) {
            }
            sessionInput = null
            sessionLog?.close()
            sessionLog = null
            process?.destroy()
            process = null
        }
    }
}
