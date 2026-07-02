import { useState } from 'react';
import styles from './ChatInput.module.css';

export default function ChatInput({ onSend, disabled }) {
  const [text, setText] = useState('');

  const handleSubmit = (e) => {
    e.preventDefault();
    if (text.trim() && !disabled) {
      onSend(text.trim());
      setText('');
    }
  };

  return (
    <form className={styles.form} onSubmit={handleSubmit}>
      <input
        className={styles.input}
        type="text"
        value={text}
        onChange={e => setText(e.target.value)}
        placeholder={disabled ? '生成中...' : '调整你的计划，如"把深蹲换掉"...'}
        disabled={disabled}
      />
      <button className={styles.btn} type="submit" disabled={disabled}>发送</button>
    </form>
  );
}
