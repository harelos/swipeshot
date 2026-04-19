'use client'
import { useState, useRef, useEffect } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Send, Sparkles } from 'lucide-react'
import { useSessionStore } from '@/store/sessionStore'
import { apiFetch } from '@/lib/apiFetch'
import toast from 'react-hot-toast'

const TOTAL_QUESTIONS = 5

// All possible quick reply sets — rendered as tappable bubbles below the chat
const QUICK_REPLIES = {
  gender: ['Man, into women', 'Woman, into men', 'Man, into men', 'Woman, into women', 'Non-binary / other'],
  vibe: ['Adventure seeker', 'Social butterfly', 'Creative soul', 'Homebody', 'Ambitious grinder', 'Mix of everything'],
  hobbies: ['Gym / Sport', 'Travel', 'Music', 'Cooking / Food', 'Art / Photography', 'Gaming', 'Reading / Podcasts', 'Outdoors / Nature'],
  style: ['Looking at camera', 'Candid / lifestyle', 'Mix of both'],
}

export default function PixelChat({ onComplete }) {
  const { chatMessages, addChatMessage, setChatMessages, setPersonalityProfile } = useSessionStore()
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [quickReplies, setQuickReplies] = useState(QUICK_REPLIES.gender)
  const [questionNum, setQuestionNum] = useState(0)
  const [isComplete, setIsComplete] = useState(false)
  const bottomRef = useRef(null)
  const inputRef = useRef(null)

  useEffect(() => {
    if (chatMessages.length === 0) {
      setChatMessages([{
        role: 'assistant',
        content: "Hey! I'm Pixel 📸\n\nI'll ask you a few quick questions so I can build photos that actually look like *you*.\n\nFirst — who are you, and who are you trying to attract?",
      }])
      setQuickReplies(QUICK_REPLIES.gender)
    } else {
      setQuickReplies([])
    }
  }, [])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [chatMessages, loading])

  async function send(text) {
    const userText = (text || input).trim()
    if (!userText || loading) return
    setInput('')
    setQuickReplies([])
    const userMsg = { role: 'user', content: userText }
    const newMessages = [...chatMessages, userMsg]
    addChatMessage(userMsg)
    setLoading(true)
    try {
      const res = await apiFetch('/api/pixel-chat', {
        method: 'POST',
        body: JSON.stringify({ messages: newMessages }),
      })
      const data = await res.json()
      if (data.error) throw new Error(data.error)
      const assistantMsg = { role: 'assistant', content: data.message }
      addChatMessage(assistantMsg)
      if (data.isComplete && data.profile) {
        setQuickReplies([])
        setPersonalityProfile(data.profile)
        setIsComplete(true)
        setQuestionNum(TOTAL_QUESTIONS)
        setTimeout(() => onComplete(data.profile), 2500)
      } else {
        // Track question progress
        setQuestionNum(prev => prev + 1)
        // Use the quickReplySet key from the backend to show the right bubbles
        const set = data.quickReplySet
        setQuickReplies(set && QUICK_REPLIES[set] ? QUICK_REPLIES[set] : [])
      }
    } catch (err) {
      toast.error('Pixel had a moment. Try again?')
      console.error(err)
    } finally {
      setLoading(false)
      inputRef.current?.focus()
    }
  }

  return (
    <div className="flex flex-col h-full">
      {/* Progress indicator */}
      <div className="flex items-center gap-2 pb-3 mb-1">
        <div className="flex gap-1 flex-1">
          {Array.from({ length: TOTAL_QUESTIONS }).map((_, i) => (
            <motion.div
              key={i}
              className="h-1 flex-1 rounded-full overflow-hidden"
              style={{ background: '#2A2A2A' }}
            >
              <motion.div
                className="h-full rounded-full"
                initial={{ width: 0 }}
                animate={{ width: i < questionNum ? '100%' : '0%' }}
                transition={{ duration: 0.4, ease: 'easeOut' }}
                style={{ background: 'linear-gradient(90deg, #FF4C6A, #ff7043)' }}
              />
            </motion.div>
          ))}
        </div>
        <span className="text-xs text-muted flex-shrink-0">{Math.min(questionNum, TOTAL_QUESTIONS)}/{TOTAL_QUESTIONS}</span>
      </div>

      <div className="flex-1 overflow-y-auto space-y-3 pb-4 no-scrollbar">
        <AnimatePresence initial={false}>
          {chatMessages.map((msg, i) => (
            <motion.div key={i} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.2 }} className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'} gap-2`}>
              {msg.role === 'assistant' && (
                <div className="w-8 h-8 rounded-full flex-shrink-0 flex items-center justify-center text-sm mt-1 shadow-lg shadow-accent/20"
                  style={{ background: 'linear-gradient(135deg, #FF4C6A, #ff7043)' }}>📸</div>
              )}
              <div className={`max-w-[78%] px-4 py-3 rounded-2xl text-sm leading-relaxed whitespace-pre-wrap ${
                msg.role === 'user'
                  ? 'text-white rounded-br-sm shadow-lg shadow-accent/10'
                  : 'bg-surface text-white rounded-bl-sm border border-border'
              }`} style={msg.role === 'user' ? { background: 'linear-gradient(135deg, #FF4C6A, #ff7043)' } : {}}>
                {msg.content.replace('PROFILE_COMPLETE:', '').replace(/```json[\s\S]*```/g, '').trim()}
              </div>
            </motion.div>
          ))}
        </AnimatePresence>

        {/* Completion celebration */}
        {isComplete && (
          <motion.div
            initial={{ opacity: 0, scale: 0.8 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ type: 'spring', bounce: 0.5 }}
            className="flex justify-center py-4"
          >
            <div className="flex items-center gap-2 px-4 py-2 rounded-full border border-accent/30 bg-accent/10">
              <Sparkles size={14} className="text-accent" />
              <span className="text-sm text-accent font-medium">Profile locked in!</span>
            </div>
          </motion.div>
        )}

        {loading && (
          <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="flex items-center gap-2">
            <div className="w-8 h-8 rounded-full flex items-center justify-center text-sm flex-shrink-0 shadow-lg shadow-accent/20"
              style={{ background: 'linear-gradient(135deg, #FF4C6A, #ff7043)' }}>📸</div>
            <div className="bg-surface border border-border rounded-2xl rounded-bl-sm px-4 py-3 flex gap-1">
              {[0,1,2].map(i => (
                <motion.div key={i} className="w-1.5 h-1.5 rounded-full bg-muted"
                  animate={{ y: [0, -4, 0] }} transition={{ duration: 0.6, repeat: Infinity, delay: i * 0.15 }} />
              ))}
            </div>
          </motion.div>
        )}
        <div ref={bottomRef} />
      </div>

      <AnimatePresence>
        {quickReplies.length > 0 && !loading && (
          <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
            className="flex flex-wrap gap-2 pb-3">
            {quickReplies.map((reply, i) => (
              <motion.button
                key={i}
                onClick={() => send(reply)}
                initial={{ opacity: 0, scale: 0.9 }}
                animate={{ opacity: 1, scale: 1 }}
                transition={{ delay: i * 0.04 }}
                className="px-3.5 py-2 rounded-full text-xs font-medium border border-border hover:border-accent hover:text-accent transition-all bg-surface hover:bg-accent/5 active:scale-95"
              >
                {reply}
              </motion.button>
            ))}
          </motion.div>
        )}
      </AnimatePresence>

      <div className="flex gap-2 items-end">
        <textarea ref={inputRef} value={input} onChange={e => setInput(e.target.value)}
          onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send() } }}
          placeholder="Type your answer..." rows={1} disabled={loading || isComplete}
          className="flex-1 bg-surface border border-border rounded-2xl px-4 py-3 text-sm text-white placeholder-muted resize-none focus:outline-none focus:border-accent/50 transition-colors disabled:opacity-50"
          style={{ maxHeight: '100px' }} />
        <button onClick={() => send()} disabled={!input.trim() || loading || isComplete}
          className="w-11 h-11 rounded-2xl flex items-center justify-center flex-shrink-0 transition-all disabled:opacity-30"
          style={{ background: input.trim() && !loading ? 'linear-gradient(135deg, #FF4C6A, #ff7043)' : '#2A2A2A' }}>
          <Send size={16} />
        </button>
      </div>
    </div>
  )
}
