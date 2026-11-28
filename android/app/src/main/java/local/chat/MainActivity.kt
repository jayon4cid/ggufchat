package local.chat

import android.app.Activity
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.view.KeyEvent
import android.view.View
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.EditText
import android.widget.ScrollView
import android.widget.TextView
import com.chaquo.python.PyObject
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform
import java.io.File
import kotlin.concurrent.thread

class MainActivity : Activity() {

    private lateinit var chatLog: TextView
    private lateinit var status: TextView
    private lateinit var input: EditText
    private lateinit var sendButton: Button
    private lateinit var stopButton: Button
    private lateinit var scroll: ScrollView
    private var modelFile: File? = null
    @Volatile private var busy = false
    private val transcript = StringBuilder()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (!Python.isStarted()) {
            Python.start(AndroidPlatform(this))
        }
        setContentView(R.layout.activity_main)
        chatLog = findViewById(R.id.chat_log)
        status = findViewById(R.id.status)
        input = findViewById(R.id.input)
        sendButton = findViewById(R.id.send)
        stopButton = findViewById(R.id.stop)
        scroll = findViewById(R.id.scroll)
        findViewById<Button>(R.id.load).setOnClickListener { pickModel() }
        sendButton.setOnClickListener { send() }
        stopButton.setOnClickListener { chat().callAttr("stop") }
        input.setOnEditorActionListener { _, actionId, event ->
            if (actionId == EditorInfo.IME_ACTION_SEND || event?.keyCode == KeyEvent.KEYCODE_ENTER) {
                send()
                true
            } else false
        }
        status.text = getString(R.string.no_model)
    }

    private fun chat(): PyObject = Python.getInstance().getModule("chat")

    private fun pickModel() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
        }
        startActivityForResult(intent, REQUEST_MODEL)
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        if (requestCode != REQUEST_MODEL) return
        if (resultCode != RESULT_OK) return
        val uri = data?.data ?: return
        loadModel(uri)
    }

    private fun sizeOf(uri: Uri): Long {
        contentResolver.query(uri, arrayOf(OpenableColumns.SIZE), null, null, null)?.use { c ->
            if (c.moveToFirst() && !c.isNull(0)) return c.getLong(0)
        }
        return -1L
    }

    private fun loadModel(uri: Uri) {
        if (busy) return
        val size = sizeOf(uri)
        if (size > MAX_MODEL_BYTES) {
            status.text = getString(R.string.load_failed,
                "file is %.2f GB; pick a 4-bit..Q5_K_M model up to 3.2 GB".format(size / 1073741824.0))
            return
        }
        busy = true
        sendButton.isEnabled = false
        status.text = getString(R.string.importing)
        thread {
            try {
                val f = File(filesDir, "model.gguf")
                val tmp = File(filesDir, "model.gguf.part")
                contentResolver.openInputStream(uri)?.use { stream ->
                    tmp.outputStream().use { out -> stream.copyTo(out, 1 shl 20) }
                } ?: throw IllegalStateException("could not open selected file")
                if (!tmp.renameTo(f)) throw IllegalStateException("could not store model")
                runOnUiThread { status.text = getString(R.string.loading) }
                val info = chat().callAttr("load_model", f.absolutePath).toString()
                modelFile = f
                runOnUiThread {
                    status.text = info
                    append(getString(R.string.model_ready))
                    sendButton.isEnabled = true
                }
            } catch (e: Exception) {
                modelFile = null
                File(filesDir, "model.gguf").delete()   // don't keep a rejected/broken model
                runOnUiThread {
                    status.text = getString(R.string.load_failed, e.message ?: e.javaClass.simpleName)
                }
            } finally {
                busy = false
            }
        }
    }

    private fun send() {
        val text = input.text.toString().trim()
        if (text.isEmpty() || modelFile == null || busy) return
        input.setText("")
        append("You: $text")
        append("Assistant: ")
        val prefix = transcript.toString()
        busy = true
        sendButton.isEnabled = false
        stopButton.isEnabled = true
        status.text = getString(R.string.generating)
        thread {
            val reply = StringBuilder()
            try {
                val py = Python.getInstance()
                val gen = chat().callAttr("stream_reply", text)
                val next = py.builtins
                var lastUi = 0L
                while (true) {
                    val chunk = next.callAttr("next", gen, null) ?: break
                    reply.append(chunk.toString())
                    val now = System.currentTimeMillis()
                    if (now - lastUi > 50) {          // throttle UI updates
                        lastUi = now
                        val shown = prefix + reply.toString()
                        runOnUiThread { setLog(shown) }
                    }
                }
                val stats = chat().callAttr("stats").toString()
                runOnUiThread {
                    transcript.setLength(0)
                    transcript.append(prefix).append(reply.toString().trim())
                    setLog(transcript.toString())
                    status.text = stats
                }
            } catch (e: Exception) {
                runOnUiThread {
                    transcript.setLength(0)
                    transcript.append(prefix).append(reply).append("\n[error: ${e.message ?: e.javaClass.simpleName}]")
                    setLog(transcript.toString())
                    status.text = getString(R.string.idle)
                }
            } finally {
                busy = false
                runOnUiThread {
                    sendButton.isEnabled = modelFile != null
                    stopButton.isEnabled = false
                }
            }
        }
    }

    private fun setLog(text: String) {
        chatLog.text = text
        scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }
    }

    private fun append(line: String) {
        if (transcript.isNotEmpty()) transcript.append("\n\n")
        transcript.append(line)
        setLog(transcript.toString())
    }

    companion object {
        private const val REQUEST_MODEL = 1
        private const val MAX_MODEL_BYTES = 3435973837L   // 3.2 GiB, matches core/gguf.py
    }
}
