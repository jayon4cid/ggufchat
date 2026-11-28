package local.chat

import android.app.Activity
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.view.KeyEvent
import android.view.View
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.EditText
import android.widget.ScrollView
import android.widget.TextView
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform
import java.io.File
import kotlin.concurrent.thread

class MainActivity : Activity() {

    private lateinit var chatLog: TextView
    private lateinit var status: TextView
    private lateinit var input: EditText
    private lateinit var sendButton: Button
    private lateinit var scroll: ScrollView
    private var modelFile: File? = null
    private var busy = false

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
        scroll = findViewById(R.id.scroll)
        findViewById<Button>(R.id.load).setOnClickListener { pickModel() }
        sendButton.setOnClickListener { send() }
        input.setOnEditorActionListener { _, actionId, event ->
            if (actionId == EditorInfo.IME_ACTION_SEND || event?.keyCode == KeyEvent.KEYCODE_ENTER) {
                send()
                true
            } else false
        }
        status.text = getString(R.string.no_model)
    }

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

    private fun loadModel(uri: Uri) {
        if (busy) return
        busy = true
        sendButton.isEnabled = false
        status.text = getString(R.string.importing)
        thread {
            try {
                val f = File(filesDir, "model.gguf")
                contentResolver.openInputStream(uri)?.use { stream ->
                    f.outputStream().use { out -> stream.copyTo(out) }
                } ?: throw IllegalStateException("could not open selected file")
                runOnUiThread { status.text = getString(R.string.loading) }
                val info = Python.getInstance().getModule("chat").callAttr("load_model", f.absolutePath).toString()
                modelFile = f
                runOnUiThread {
                    status.text = info
                    append(getString(R.string.model_ready))
                    sendButton.isEnabled = true
                }
            } catch (e: Exception) {
                modelFile = null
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
        busy = true
        sendButton.isEnabled = false
        status.text = getString(R.string.generating)
        thread {
            try {
                val reply = Python.getInstance().getModule("chat")
                    .callAttr("chat_reply", text).toString()
                runOnUiThread {
                    append("Assistant: $reply")
                    status.text = getString(R.string.idle)
                }
            } catch (e: Exception) {
                runOnUiThread {
                    append("Error: ${e.message ?: e.javaClass.simpleName}")
                    status.text = getString(R.string.idle)
                }
            } finally {
                busy = false
                runOnUiThread { sendButton.isEnabled = modelFile != null }
            }
        }
    }

    private fun append(line: String) {
        chatLog.text = if (chatLog.text.isEmpty()) line else chatLog.text.toString() + "\n\n" + line
        scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }
    }

    companion object {
        private const val REQUEST_MODEL = 1
    }
}
