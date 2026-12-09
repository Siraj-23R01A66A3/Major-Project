import React, { useState, useEffect } from 'react';
import { Sidebar } from './Sidebar';
import { Header } from './Header';
import { HardwareInfo } from '../../types';
import { ModelsAPI } from '../../services/api';

interface LayoutProps {
  currentPage: string;
  onNavigate: (page: string) => void;
  title: string;
  subtitle: string;
  children: React.ReactNode;
}

export const Layout: React.FC<LayoutProps> = ({
  currentPage,
  onNavigate,
  title,
  subtitle,
  children,
}) => {
  const [hardware, setHardware] = useState<HardwareInfo | null>(null);

  useEffect(() => {
    ModelsAPI.hardware()
      .then((data) => setHardware(data))
      .catch((err) => console.error("Hardware query failed:", err));
  }, []);

  return (
    <div className="flex min-h-screen bg-slate-50 font-sans">
      <Sidebar currentPage={currentPage} onNavigate={onNavigate} />
      <div className="flex-1 flex flex-col min-w-0">
        <Header title={title} subtitle={subtitle} hardware={hardware} />
        <main className="flex-1 p-8 max-w-7xl w-full mx-auto">
          {children}
        </main>
      </div>
    </div>
  );
};
