import { useState, useEffect, useRef } from 'react';
import MessageBubble from './MessageBubble';
import ProfileForm from './ProfileForm';
import ChatInput from './ChatInput';
import styles from './ChatContainer.module.css';

export default function ChatContainer({
  messages, isLoading, error,
  onSend, onSubmitProfile,
}) {
  const [collapsed, setCollapsed] = useState(false);
  const bottomRef = useRef(null);

  const chatMsgs = messages.filter(m => m.type !== 'form');

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  return (
    <div className={styles.wrapper}>
      <div className={`${styles.topPanel} ${collapsed ? styles.collapsed : ''}`}>
        <div className={styles.formWrapper}>
          <p className={styles.formHint}>填写身体状况，AI 为你定制训练计划</p>
          <ProfileForm onSubmit={onSubmitProfile} />
        </div>
      </div>

      <div className={styles.bottomPanel}>
        <div className={styles.divider}>
          <button
            className={styles.toggleBtn}
            onClick={() => setCollapsed(c => !c)}
          >
            <span className={styles.toggleIcon}>{collapsed ? '▼' : '▲'}</span>
            <span>{collapsed ? '展开信息表单' : '收起信息表单'}</span>
          </button>
        </div>

        <div className={styles.messages}>
          {chatMsgs.map((msg) => (
            <MessageBubble key={msg.id} message={msg} onSubmitProfile={onSubmitProfile} />
          ))}

          {isLoading && (
            <div className={styles.loading}>
              <span className={styles.dot}>●</span>
              <span className={styles.dot}>●</span>
              <span className={styles.dot}>●</span>
            </div>
          )}

          {error && (
            <div className={styles.error}>
              错误: {error}
              <button onClick={() => window.location.reload()}>重试</button>
            </div>
          )}

          {chatMsgs.length === 0 && !isLoading && !error && (
            <div className={styles.placeholder}>
              <div className={styles.placeholderIcon}>🏋️</div>
              <h2>智能健身教练</h2>
              <p>填写上方表单，AI 将为你<br/>生成个性化训练计划</p>
            </div>
          )}

          <div ref={bottomRef} />
        </div>

        <ChatInput onSend={onSend} disabled={isLoading} />
      </div>
    </div>
  );
}
